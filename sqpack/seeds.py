"""Configurations de départ pour le resserrage.

Les meilleurs empilements connus ont presque tous la même anatomie : des carrés axis-aligned
rangés en escalier dans deux coins opposés, et une bande de carrés tournés (souvent à 45°)
le long de la diagonale. Les graines ci-dessous reproduisent cette anatomie avec des paramètres
aléatoires ; le resserrage (squeeze.py) se charge ensuite de la rendre serrée et légale.

Toutes les fonctions renvoient des tableaux numpy (n, 3) = (x, y, angle) dans la boîte [0, L]².
"""
import math

import numpy as np

from .geometry import penetration, half_extent, grid_solution

SQ2 = math.sqrt(2.0)

grid = grid_solution

# Types de mutation (voir mutate) et leur probabilité quand le type n'est pas imposé.
MUTATIONS = {"bruit": 0.35, "amas": 0.25, "orientation": 0.20, "deplacement": 0.20}


def random_config(n, L, rng):
    th = rng.uniform(0, np.pi / 2, n)
    h = half_extent(th)
    xy = h[:, None] + (L - 2 * h[:, None]) * rng.random((n, 2))
    return np.column_stack([xy, th])


def _greedy_fill(placed, cands, L, gap=0.0, tol=1e-9):
    """Ajoute les candidats (m,3) un par un s'ils restent dans la boîte et sont séparés d'au moins `gap`
    de tout carré posé (gap=0 : le simple contact est accepté, à tol près).

    gap doit rester nul pour les réseaux de cases unitaires : deux cases voisines sont exactement en contact,
    et un gap > 0 n'en laisserait passer qu'une sur deux (les graines structurées échouaient toutes ainsi).
    Seuls les carrés posés assez proches sont testés : la pénétration SAT vaut au plus
    (1+√2)/2 − ‖d‖/√2, donc au-delà de ‖d‖ = √2·((1+√2)/2 + gap) le test passe forcément."""
    cands = np.asarray(cands, dtype=np.float64).reshape(-1, 3)
    buf = np.empty((len(placed) + len(cands), 3))
    m = len(placed)
    if m:
        buf[:m] = placed
    h = half_extent(cands[:, 2])
    inside = ((cands[:, 0] - h >= -1e-9) & (cands[:, 1] - h >= -1e-9)
              & (cands[:, 0] + h <= L + 1e-9) & (cands[:, 1] + h <= L + 1e-9))
    r2 = (SQ2 * ((1 + SQ2) / 2 + gap) + 1e-9) ** 2
    for c in cands[inside]:
        if m:
            near = buf[:m][((buf[:m, :2] - c[:2]) ** 2).sum(1) < r2]
            if len(near) and penetration(near, c[None]).max() > tol - gap:
                continue
        buf[m] = c
        m += 1
    return buf[:m]


def _corner_lattices(L):
    """Cases unitaires axis-aligned ancrées dans les coins haut-gauche et bas-droite, triées par proximité du coin."""
    k = int(math.floor(L))
    a = [(i + 0.5, L - j - 0.5, i + j) for i in range(k) for j in range(k)]
    b = [(L - i - 0.5, j + 0.5, i + j) for i in range(k) for j in range(k)]
    cells = sorted(a + b, key=lambda t: t[2])
    return np.array([[x, y, 0.0] for x, y, _ in cells])


def diagonal_band(n, L, rng, rows=None, theta=None):
    """Bande de `rows` rangées de carrés tournés de `theta` le long de la diagonale (0,0)-(L,L),
    coins opposés remplis en escalier. Renvoie None si on n'arrive pas à placer n carrés."""
    rows = rows if rows is not None else int(rng.integers(1, 4))
    theta = theta if theta is not None else (np.pi / 4 if rng.random() < 0.7 else rng.uniform(0.2, np.pi / 4))
    u_dir = np.array([1.0, 1.0]) / SQ2          # le long de la diagonale
    v_dir = np.array([-1.0, 1.0]) / SQ2         # perpendiculaire
    tilted = []
    gap = 1.0 + rng.uniform(0.0, 0.05)
    shift = rng.uniform(0, 0.5)
    for r in range(rows):
        v = (r - (rows - 1) / 2) * gap
        for t in np.arange(-L, L, gap):
            c = np.array([L / 2, L / 2]) + (t + shift * (r % 2)) * u_dir + v * v_dir
            tilted.append([c[0], c[1], theta])
    tilted = np.array(tilted)
    rng.shuffle(tilted)
    placed = _greedy_fill([], tilted, L)
    placed = _greedy_fill(placed, _corner_lattices(L), L)
    if len(placed) < n:
        return None
    return placed[rng.choice(len(placed), n, replace=False)]


def tilted_block(n, L, rng):
    """Grille dans laquelle un bloc r×c est remplacé par un bloc tourné d'un angle quelconque."""
    r, c = int(rng.integers(1, 4)), int(rng.integers(2, 5))
    th = rng.uniform(0.1, np.pi / 4)
    cx, cy = rng.uniform(0.3 * L, 0.7 * L, 2)
    ct, st = math.cos(th), math.sin(th)
    blk = []
    for i in range(c):
        for j in range(r):
            dx, dy = i - (c - 1) / 2, j - (r - 1) / 2
            blk.append([cx + ct * dx - st * dy, cy + st * dx + ct * dy, th])
    placed = _greedy_fill([], np.array(blk), L)
    k = int(math.floor(L))
    cells = np.array([[i + 0.5, j + 0.5, 0.0] for i in range(k) for j in range(k)]
                     + [[L - i - 0.5, L - j - 0.5, 0.0] for i in range(k) for j in range(k)])
    rng.shuffle(cells)
    placed = _greedy_fill(placed, cells, L)
    if len(placed) < n:
        return None
    return placed[rng.choice(len(placed), n, replace=False)]


def seed_box_ranges(n, L_best=None):
    """Intervalles de côté de boîte pour les graines : (large, proche du meilleur L connu ou None).

    Large : de ~⌈√n⌉−1 à ⌈√n⌉+½ (exploration). Proche : [L_best − 0.2, L_best + 0.4], là où se trouvent
    les structures capables de battre le record actuel."""
    L0 = math.ceil(math.sqrt(n))
    wide = (max(math.sqrt(n), L0 - 1) + 0.1, L0 + 0.5)
    if L_best is None:
        return wide, None
    near = (max(math.sqrt(n) + 0.05, L_best - 0.2), min(L0 + 0.5, L_best + 0.4))
    return wide, near if near[0] < near[1] else None


def structured_seeds(n, B, rng, L_best=None, near_frac=0.5, L_lo=None, L_hi=None, with_kind=False):
    """B graines (P, L) pour n carrés : bandes diagonales (60 %), blocs tournés (25 %), aléatoires (15 %).

    Une fraction `near_frac` des côtés de boîte est tirée autour de `L_best` (meilleur L actuel), le reste
    dans l'intervalle large. Une graine structurée qui échoue (moins de n carrés placés) est retirée,
    au lieu d'être remplacée par une configuration aléatoire.
    with_kind=True : renvoie des triplets (P, L, type) avec type parmi "bande", "bloc", "aleatoire"."""
    L0 = math.ceil(math.sqrt(n))
    wide, near = seed_box_ranges(n, L_best)
    wide = (wide[0] if L_lo is None else L_lo, wide[1] if L_hi is None else L_hi)
    out, tries = [], 0
    while len(out) < B and tries < 20 * B:
        tries += 1
        lo, hi = near if near is not None and rng.random() < near_frac else wide
        L = rng.uniform(lo, hi)
        u = rng.random()
        if u < 0.6:
            P, kind = diagonal_band(n, L, rng), "bande"
        elif u < 0.85:
            P, kind = tilted_block(n, L, rng), "bloc"
        else:
            L = L0 + 0.5
            P, kind = random_config(n, L, rng), "aleatoire"
        if P is not None:
            out.append((P, max(L, 1.0), kind))
    while len(out) < B:                                 # filet de sécurité si les graines structurées échouent
        out.append((random_config(n, L0 + 0.5, rng), L0 + 0.5, "aleatoire"))
    return out if with_kind else [(P, L) for P, L, _ in out]


def mutate(P, L, rng, strength=1.0, kind=None, info=False):
    """Perturbation d'une élite (n,3) de côté L. La boîte est d'abord desserrée d'un facteur f (1 à 1+6 %·strength).

    kind (tiré selon MUTATIONS si None) :
      "bruit"       : petit bruit sur la position et l'angle de tous les carrés ;
      "amas"        : rotation rigide des carrés proches d'un centre tiré au hasard ;
      "orientation" : 1 à 3 carrés reçoivent un nouvel angle (0, 45° ou quelconque) ;
      "deplacement" : un carré est retiré et reposé n'importe où dans la boîte.
    Renvoie (P, L), ou (P, L, {"kind", "moved": indices des carrés modifiés, "scale": f}) si info=True."""
    P = P.copy()
    n = len(P)
    f = rng.uniform(1.0, 1.0 + 0.06 * strength)         # on desserre un peu pour laisser bouger
    P[:, :2] *= f
    L = L * f
    if kind is None:
        kind = rng.choice(list(MUTATIONS), p=list(MUTATIONS.values()))
    if kind == "bruit":
        P[:, :2] += 0.04 * strength * rng.standard_normal((n, 2))
        P[:, 2] += 0.1 * strength * rng.standard_normal(n)
        moved = np.arange(n)
    elif kind == "amas":
        c = P[rng.integers(n), :2]
        rad = rng.uniform(1.0, 2.5)
        m = np.linalg.norm(P[:, :2] - c, axis=1) < rad
        a = rng.normal(0, 0.3 * strength)
        ca, sa = math.cos(a), math.sin(a)
        d = P[m, :2] - c
        P[m, :2] = c + d @ np.array([[ca, sa], [-sa, ca]])
        P[m, 2] += a
        moved = np.flatnonzero(m)
    elif kind == "orientation":
        k = rng.choice(n, size=min(n, int(rng.integers(1, 4))), replace=False)
        P[k, 2] = rng.choice([0.0, np.pi / 4, rng.uniform(0, np.pi / 2)], size=len(k))
        moved = np.sort(k)
    elif kind == "deplacement":
        k = rng.integers(n)
        P[k, :2] = rng.uniform(0.5, L - 0.5, 2)
        P[k, 2] = rng.uniform(0, np.pi / 2)
        moved = np.array([k])
    else:
        raise ValueError(f"mutation inconnue : {kind!r} (choix : {', '.join(MUTATIONS)})")
    h = half_extent(P[:, 2])
    P[:, :2] = np.clip(P[:, :2], h[:, None], L - h[:, None])
    if info:
        return P, L, {"kind": str(kind), "moved": moved, "scale": f}
    return P, L
