"""Algorithme de resserrage ("squeeze") batché sur GPU.

Entrée : des configurations (B, n, 3) dans une boîte [0, L0]².
1. Résolution : on minimise la pénalité de chevauchement + murs à L fixe (si impossible -> on agrandit la boîte).
2. Resserrage : on essaie L <- L·(1-eps) (positions mises à l'échelle), on re-relaxe ;
   si la configuration est exactement légale on accepte et eps augmente, sinon on revient en arrière et eps est divisé par 2.
Chaque instance du batch a son propre L et son propre eps. Les instances de n différents sont mélangées
grâce au masque `valid` (carrés fantômes ignorés).

Précision : tout est en float64 par défaut. Les positions acceptées, L et le test de légalité sont toujours en
float64 : une étape n'est acceptée que si la configuration est exactement légale en float64, et la vérification
avant tout enregistrement (verify.py) est en numpy float64. La relaxation peut tourner en float32 (dtype=...), mais
c'est inutile : mesuré le 2026-12-02 (RTX 4070 SUPER), avec les listes de voisins le calcul est limité par le
lancement des noyaux GPU et non par le calcul, donc float32 n'est pas plus rapide, et il donne des L un peu moins
bons pour les grands n (+1e-3 à +3e-3 sur n = 150..700).

Listes de voisins : deux carrés unitaires dont les centres sont à plus de √2 ne peuvent pas se chevaucher, quel que
soit leur angle. On ne calcule donc que les paires à moins de √2 + SKIN, et la liste est reconstruite dès qu'un carré
a bougé de plus de SKIN/2 depuis sa construction (vérifié tous les 10 pas). Le test de légalité reconstruit sa propre
liste à √2 : il est exact. Coût par pas : O(n) paires au lieu de n(n-1)/2.
"""
import math

import torch
import torch.nn.functional as F

DT = torch.float64        # positions acceptées, L, test de légalité, et relaxation par défaut
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CONTACT = math.sqrt(2.0)  # au-delà de cette distance entre centres, aucun chevauchement possible
SKIN = 0.5                # marge de la liste de voisins (reconstruite quand un carré a bougé de SKIN/2)
BUILD_CHUNK = 2 ** 23     # paires examinées à la fois pour construire une liste de voisins (borne la mémoire)

# Paramètres de la passe finale (petite marge, petit pas, float64) qui récupère les derniers 1e-5..1e-4.
FINE = dict(iters=40, inner=200, lr=1e-4, eps0=2e-3, eps_min=1e-7, margin=1e-10, grow_tries=2, dtype=torch.float64)


def _depth(dx, dy, ci, si, cj, sj):
    h = 0.5 + 0.5 * ((ci * cj + si * sj).abs() + (si * cj - ci * sj).abs())
    proj = torch.maximum(torch.maximum((dx * ci + dy * si).abs(), (dy * ci - dx * si).abs()),
                         torch.maximum((dx * cj + dy * sj).abs(), (dy * cj - dx * sj).abs()))
    return h - proj


def pair_depth(P, I, J):
    """(B,n,3), paires (M,) -> (B,M) profondeur de pénétration SAT (>0 = chevauchement).

    Même formule que geometry.pair_penetration (voir sa docstring)."""
    c, s = torch.cos(P[..., 2]), torch.sin(P[..., 2])
    return _depth(P[:, J, 0] - P[:, I, 0], P[:, J, 1] - P[:, I, 1], c[:, I], s[:, I], c[:, J], s[:, J])


def _rows_depth(A, C):
    """Profondeur de pénétration entre les lignes (K,3) de A et de C."""
    ta, tc = A[:, 2], C[:, 2]
    return _depth(C[:, 0] - A[:, 0], C[:, 1] - A[:, 1], ta.cos(), ta.sin(), tc.cos(), tc.sin())


def _flat(nb, n):
    """(b, i, j) -> indices (fi, fj) dans P.reshape(-1, 3)."""
    b, i, j = nb
    return b * n + i, b * n + j


def nb_depth(P, nb):
    """(B,n,3), liste de voisins nb = (b, i, j) de longueur K -> (K,) profondeur de pénétration."""
    fi, fj = _flat(nb, P.shape[1])
    Pf = P.reshape(-1, 3)
    return _rows_depth(Pf.index_select(0, fi), Pf.index_select(0, fj))


@torch.no_grad()
def neighbor_pairs(P, valid, cutoff):
    """Paires (b, i, j), i<j, de carrés valides dont les centres sont à moins de `cutoff` (calcul exact).

    Les distances sont calculées par blocs d'instances (BUILD_CHUNK paires à la fois) pour borner la mémoire."""
    B, n, _ = P.shape
    I, J = torch.triu_indices(n, n, 1, device=P.device)
    if len(I) == 0:
        e = torch.empty(0, dtype=torch.long, device=P.device)
        return e, e, e
    xy = P[..., :2]
    step = max(1, BUILD_CHUNK // len(I))
    bs, ms = [], []
    for b0 in range(0, B, step):
        d = xy[b0:b0 + step, J] - xy[b0:b0 + step, I]
        v = valid[b0:b0 + step]
        near = (d.square().sum(-1) < cutoff * cutoff) & v[:, I] & v[:, J]
        bb, mm = near.nonzero(as_tuple=True)
        bs.append(bb + b0)
        ms.append(mm)
    b, m = torch.cat(bs), torch.cat(ms)
    return b, I[m], J[m]


def half_ext(theta):
    return 0.5 * (theta.cos().abs() + theta.sin().abs())


def wall_excess(P, L):
    """(B,n,2) dépassement de la boîte [0,L]² sur chaque axe (>0 = dehors) : max des deux murs de l'axe,
    |x − L/2| + h − L/2 (un seul des deux murs peut être dépassé, car 2h <= √2 < L)."""
    h = half_ext(P[..., 2])[..., None]
    half = (L / 2)[:, None, None]
    return (P[..., :2] - half).abs() + h - half


def penalty(P, L, nb, valid, margin):
    """(B,) somme des carrés des chevauchements (paires de nb) et des dépassements de murs, marge comprise."""
    o = F.relu(nb_depth(P, nb) + margin)
    pen = torch.zeros(len(P), dtype=P.dtype, device=P.device).index_add(0, nb[0], o * o)
    w = F.relu(wall_excess(P, L) + margin) * valid[..., None]
    return pen + (w * w).sum((1, 2))


def _loss(P, L, fi, fj, vmask, margin):
    """Pénalité totale du batch (scalaire), en un minimum de noyaux GPU (utilisée à chaque pas de relax)."""
    Pf = P.reshape(-1, 3)
    o = F.relu(_rows_depth(Pf.index_select(0, fi), Pf.index_select(0, fj)) + margin)
    w = F.relu(wall_excess(P, L) + margin) * vmask
    return (o * o).sum() + (w * w).sum()


@torch.no_grad()
def is_legal(P, L, valid, tol=0.0):
    """(B,) vrai si aucune pénétration ni aucun dépassement de mur ne dépasse tol. Exact (liste reconstruite à √2) ;
    à appeler en float64."""
    nb = neighbor_pairs(P, valid, CONTACT + 1e-9)
    worst = torch.full((len(P),), -math.inf, dtype=P.dtype, device=P.device)
    if len(nb[0]):
        worst = worst.scatter_reduce(0, nb[0], nb_depth(P, nb), reduce="amax")
    w = wall_excess(P, L).masked_fill(~valid[..., None], -math.inf).amax((1, 2))
    return (worst <= tol) & (w <= tol)


def relax(P, L, valid, steps, lr, margin, cb=None, cb_every=10, skin=SKIN):
    """Adam sur (x,y,θ) pour annuler la pénalité à L fixe (lr en cosinus jusqu'à lr/1000), dans la précision de P.

    Liste de voisins à √2 + skin, reconstruite dès qu'un carré a bougé de plus de skin/2."""
    P = P.clone().requires_grad_(True)
    opt = torch.optim.Adam([P], lr=lr, fused=P.is_cuda)
    cut = CONTACT + skin
    n = P.shape[1]
    vmask = valid[..., None].to(P.dtype)
    ref = P.detach()[..., :2].clone()
    fi, fj = _flat(neighbor_pairs(P.detach(), valid, cut), n)
    for t in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr * (1e-3 + (1 - 1e-3) * 0.5 * (1 + math.cos(math.pi * t / steps)))
        if t and t % 10 == 0:
            moved = (P.detach()[..., :2] - ref).square().sum(-1).masked_fill(~valid, 0.0).amax()
            if moved.item() > (skin / 2) ** 2:
                ref = P.detach()[..., :2].clone()
                fi, fj = _flat(neighbor_pairs(P.detach(), valid, cut), n)
        loss = _loss(P, L, fi, fj, vmask, margin)
        if t % 10 == 0 and loss.item() == 0.0:          # liste à jour ici : la pénalité est exacte
            break
        opt.zero_grad()
        loss.backward()
        opt.step()
        if cb is not None and t % cb_every == 0:
            cb(P.detach(), L)
    return P.detach()


@torch.no_grad()
def bbox_normalize(P, vm):
    """Recale chaque config à l'origine ; renvoie (P, côté de la boîte englobante)."""
    h = half_ext(P[..., 2])
    big = torch.tensor(1e9, dtype=P.dtype, device=P.device)
    x0 = torch.where(vm, P[..., 0] - h, big).amin(1)
    y0 = torch.where(vm, P[..., 1] - h, big).amin(1)
    x1 = torch.where(vm, P[..., 0] + h, -big).amax(1)
    y1 = torch.where(vm, P[..., 1] + h, -big).amax(1)
    P = P.clone()
    P[..., 0] -= x0[:, None]
    P[..., 1] -= y0[:, None]
    return P, torch.maximum(x1 - x0, y1 - y0)


def squeeze(P0, L0, valid, iters=40, inner=100, lr=0.01, eps0=0.04, eps_min=2e-4, margin=1e-5,
            grow_tries=8, cb=None, cb_every=10, dtype=DT):
    """P0 (B,n,3), L0 (B,), valid (B,n) bool. Retourne (P, L_bbox, ok) en float64 ; ok=False si jamais légalisée.

    dtype : précision de la relaxation (float64 par défaut). Positions acceptées, L et légalité : float64."""
    P = P0.to(dev, DT).clone()
    L = L0.to(dev, DT).clone()
    valid = valid.to(dev)

    def rel(Q, Lq, steps):
        return relax(Q.to(dtype), Lq.to(dtype), valid, steps, lr, margin, cb, cb_every).to(DT)

    ok = torch.zeros(len(P), dtype=torch.bool, device=dev)
    for g in range(grow_tries):                       # 1) résolution des chevauchements (boîte agrandie si besoin)
        P = rel(P, L, 2 * inner)
        ok = is_legal(P, L, valid)
        if ok.all() or g == grow_tries - 1:
            break
        f = torch.where(ok, 1.0, 1.05).to(DT)
        P[..., :2] *= f[:, None, None]
        L *= f
    bestP, bestL = P.clone(), L.clone()
    eps = torch.where(ok, eps0, 0.0).to(DT)
    for _ in range(iters):                            # 2) resserrage
        act = eps > eps_min
        if not act.any():
            break
        Lt = torch.where(act, bestL * (1 - eps), bestL)
        Q = bestP.clone()
        Q[..., :2] *= (Lt / bestL)[:, None, None]
        Q = rel(Q, Lt, inner)
        good = act & is_legal(Q, Lt, valid)
        bestP[good], bestL[good] = Q[good], Lt[good]
        eps = torch.where(good, (eps * 1.5).clamp(max=2 * eps0), torch.where(act, eps * 0.5, eps))
    P, Lbb = bbox_normalize(bestP, valid)
    Lbb = torch.where(ok, Lbb, torch.full_like(Lbb, math.inf))
    return P, Lbb, ok
