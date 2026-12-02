"""Géométrie exacte (numpy, float64) pour des carrés unitaires orientés.

Convention : une configuration est un tableau P de forme (n, 3) = (x_centre, y_centre, angle en radians).

Profondeur de pénétration SAT entre deux carrés unitaires i et j (axes séparateurs = les 4 normales) :
pour deux carrés de même taille, la demi-largeur projetée de la paire est la même sur les 4 axes,
h = 1/2 + 1/2·(|cos δ| + |sin δ|) avec δ = θj − θi, d'où
    pénétration = h − max(|d·Ui|, |d·Vi|, |d·Uj|, |d·Vj|),   d = centre_j − centre_i.
> 0 : les intérieurs s'intersectent ; <= 0 : séparés ou simplement en contact.
La version torch (squeeze.pair_depth) utilise exactement la même formule.
"""
import math

import numpy as np
from scipy.spatial import cKDTree

# Deux carrés unitaires dont les centres sont à distance >= √2 (somme des rayons circonscrits) sont disjoints.
CONTACT_RADIUS = math.sqrt(2.0) + 1e-9


def half_extent(theta):
    """Demi-largeur de la boîte englobante axis-aligned d'un carré unitaire tourné de theta."""
    return 0.5 * (np.abs(np.cos(theta)) + np.abs(np.sin(theta)))


def _depth(dx, dy, ci, si, cj, sj):
    h = 0.5 + 0.5 * (np.abs(ci * cj + si * sj) + np.abs(si * cj - ci * sj))
    proj = np.maximum(np.maximum(np.abs(dx * ci + dy * si), np.abs(dy * ci - dx * si)),
                      np.maximum(np.abs(dx * cj + dy * sj), np.abs(dy * cj - dx * sj)))
    return h - proj


def penetration(A, B):
    """Profondeur de pénétration SAT entre chaque carré de A (m,3) et de B (k,3) -> (m,k)."""
    A = np.asarray(A, dtype=np.float64).reshape(-1, 3)
    B = np.asarray(B, dtype=np.float64).reshape(-1, 3)
    ca, sa = np.cos(A[:, 2])[:, None], np.sin(A[:, 2])[:, None]
    cb, sb = np.cos(B[:, 2])[None, :], np.sin(B[:, 2])[None, :]
    dx = B[None, :, 0] - A[:, None, 0]
    dy = B[None, :, 1] - A[:, None, 1]
    return _depth(dx, dy, ca, sa, cb, sb)


def pair_penetration(P, I, J):
    """Profondeur de pénétration des paires (I[k], J[k]) de la configuration P -> (len(I),)."""
    c, s = np.cos(P[:, 2]), np.sin(P[:, 2])
    return _depth(P[J, 0] - P[I, 0], P[J, 1] - P[I, 1], c[I], s[I], c[J], s[J])


def near_pairs(P, r=CONTACT_RADIUS):
    """Paires i<j dont les centres sont à moins de r : les seules qui peuvent se chevaucher. O(n log n)."""
    P = np.asarray(P, dtype=np.float64)
    if len(P) < 2:
        e = np.zeros(0, dtype=np.int64)
        return e, e
    pairs = cKDTree(P[:, :2]).query_pairs(r, output_type="ndarray")
    return pairs[:, 0].astype(np.int64), pairs[:, 1].astype(np.int64)


def bbox(P):
    h = half_extent(P[:, 2])
    return (P[:, 0] - h).min(), (P[:, 1] - h).min(), (P[:, 0] + h).max(), (P[:, 1] + h).max()


def container_side(P):
    """Côté du plus petit carré axis-aligned contenant tous les carrés."""
    x0, y0, x1, y1 = bbox(P)
    return max(x1 - x0, y1 - y0)


def score(n, L):
    return L / math.sqrt(n) - 1.0


def grid_solution(n):
    """Grille ⌈√n⌉ × ⌈√n⌉ remplie ligne par ligne : toujours légale, côté ⌈√n⌉."""
    k = math.ceil(math.sqrt(n))
    i = np.arange(n)
    return np.stack([i % k + 0.5, i // k + 0.5, np.zeros(n)], 1).astype(np.float64)


def corners(P):
    """(n,4,2) coins de chaque carré (pour le tracé)."""
    loc = np.array([[-.5, -.5], [.5, -.5], [.5, .5], [-.5, .5]])
    c, s = np.cos(P[:, 2]), np.sin(P[:, 2])
    R = np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2)  # (n,2,2)
    return P[:, None, :2] + np.einsum("nij,kj->nki", R, loc)
