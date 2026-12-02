"""Algorithme de resserrage ("squeeze") batché sur GPU, en float64.

Entrée : des configurations (B, n, 3) dans une boîte [0, L0]².
1. Résolution : on minimise la pénalité de chevauchement + murs à L fixe (si impossible -> on agrandit la boîte).
2. Resserrage : on essaie L <- L·(1-eps) (positions mises à l'échelle), on re-relaxe ;
   si la configuration est exactement légale on accepte et eps augmente, sinon on revient en arrière et eps est divisé par 2.
Chaque instance du batch a son propre L et son propre eps. Les instances de n différents sont mélangées
grâce au masque `valid` (carrés fantômes ignorés).

Les chevauchements ne sont calculés que sur les n(n-1)/2 paires i<j (et non sur la matrice n×n complète) :
deux fois moins de calcul et de mémoire, résultat identique.
"""
import math
import torch
import torch.nn.functional as F

DT = torch.float64
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Paramètres de la passe finale (petite marge, petit pas) qui récupère les derniers 1e-5..1e-4.
FINE = dict(iters=40, inner=200, lr=1e-4, eps0=2e-3, eps_min=1e-7, margin=1e-10, grow_tries=2)


def pair_depth(P, I, J):
    """(B,n,3), paires (M,) -> (B,M) profondeur de pénétration SAT (>0 = chevauchement).

    Même formule que geometry.pair_penetration (voir sa docstring)."""
    c, s = torch.cos(P[..., 2]), torch.sin(P[..., 2])
    ci, si, cj, sj = c[:, I], s[:, I], c[:, J], s[:, J]
    dx = P[:, J, 0] - P[:, I, 0]
    dy = P[:, J, 1] - P[:, I, 1]
    h = 0.5 + 0.5 * ((ci * cj + si * sj).abs() + (si * cj - ci * sj).abs())
    proj = torch.maximum(torch.maximum((dx * ci + dy * si).abs(), (dy * ci - dx * si).abs()),
                         torch.maximum((dx * cj + dy * sj).abs(), (dy * cj - dx * sj).abs()))
    return h - proj


def half_ext(theta):
    return 0.5 * (theta.cos().abs() + theta.sin().abs())


def wall_viol(P, L):
    """(B,n,4) dépassements des 4 murs de la boîte [0,L]² (>0 = dehors)."""
    h = half_ext(P[..., 2])
    Lb = L[:, None]
    return torch.stack([h - P[..., 0], P[..., 0] + h - Lb, h - P[..., 1], P[..., 1] + h - Lb], -1)


def masks(valid):
    """valid (B,n) -> (I, J, pv, vm) : indices des paires i<j, paires actives (B,M), carrés actifs (B,n)."""
    n = valid.shape[1]
    I, J = torch.triu_indices(n, n, 1, device=valid.device)
    return I, J, valid[:, I] & valid[:, J], valid


def penalty(P, L, pairs, margin):
    I, J, pv, vm = pairs
    o = F.relu(pair_depth(P, I, J) + margin) * pv
    w = F.relu(wall_viol(P, L) + margin) * vm[..., None]
    return (o ** 2).sum(1) + (w ** 2).sum((1, 2))


@torch.no_grad()
def is_legal(P, L, pairs, tol=0.0):
    I, J, pv, vm = pairs
    o = pair_depth(P, I, J).masked_fill(~pv, -math.inf)
    o = o.amax(1) if o.shape[1] else torch.full((len(P),), -math.inf, dtype=P.dtype, device=P.device)
    w = wall_viol(P, L).masked_fill(~vm[..., None], -math.inf).amax((1, 2))
    return (o <= tol) & (w <= tol)


def relax(P, L, pairs, steps, lr, margin, cb=None, cb_every=10):
    """Adam sur (x,y,θ) pour annuler la pénalité à L fixe (lr en cosinus jusqu'à lr/1000)."""
    P = P.clone().requires_grad_(True)
    opt = torch.optim.Adam([P], lr=lr)
    for t in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr * (1e-3 + (1 - 1e-3) * 0.5 * (1 + math.cos(math.pi * t / steps)))
        loss = penalty(P, L, pairs, margin).sum()
        if t % 10 == 0 and loss.item() == 0.0:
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
            grow_tries=8, cb=None, cb_every=10):
    """P0 (B,n,3), L0 (B,), valid (B,n) bool. Retourne (P, L_bbox, ok) ; ok=False si jamais légalisée."""
    P = P0.to(dev, DT).clone()
    L = L0.to(dev, DT).clone()
    pairs = masks(valid.to(dev))
    ok = torch.zeros(len(P), dtype=torch.bool, device=dev)
    for g in range(grow_tries):                       # 1) résolution des chevauchements (boîte agrandie si besoin)
        P = relax(P, L, pairs, 2 * inner, lr, margin, cb, cb_every)
        ok = is_legal(P, L, pairs)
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
        Q = relax(Q, Lt, pairs, inner, lr, margin, cb, cb_every)
        good = act & is_legal(Q, Lt, pairs)
        bestP[good], bestL[good] = Q[good], Lt[good]
        eps = torch.where(good, (eps * 1.5).clamp(max=2 * eps0), torch.where(act, eps * 0.5, eps))
    P, Lbb = bbox_normalize(bestP, pairs[3])
    Lbb = torch.where(ok, Lbb, torch.full_like(Lbb, math.inf))
    return P, Lbb, ok
