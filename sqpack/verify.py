"""Vérification d'une configuration / d'un fichier de soumission Squares in Square.

Usage CLI :
    python -m sqpack.verify submission.csv            # vérifie toutes les configurations
    python -m sqpack.verify submission.csv --plot 5   # + affiche la configuration n=5
    python -m sqpack.verify submission.csv --tol 1e-9
"""
import argparse
import math
import sys

import numpy as np
import pandas as pd

from .geometry import near_pairs, pair_penetration, container_side, score, bbox, corners

DEFAULT_TOL = 1e-9   # pénétration tolérée (bruit d'arrondi) ; le resserrage, lui, n'accepte que <= 0


def check_config(P, n=None, tol=DEFAULT_TOL):
    """Vérifie une configuration P (n,3). Retourne un dict avec le verdict et les détails.

    Seules les paires de centres à moins de √2 sont testées (les autres ne peuvent pas se chevaucher) :
    le résultat est identique au test de toutes les paires, en O(n log n) au lieu de O(n²)."""
    P = np.asarray(P, dtype=np.float64)
    errors = []
    if P.ndim != 2 or P.shape[1] != 3:
        return {"valid": False, "errors": [f"forme {P.shape} != (n,3)"]}
    if n is not None and len(P) != n:
        errors.append(f"{len(P)} carrés au lieu de {n}")
    n = len(P)
    if n == 0:
        return {"valid": False, "errors": errors + ["configuration vide"], "n": 0}
    if not np.isfinite(P).all():
        errors.append("valeurs non finies (NaN/inf)")
        return {"valid": False, "errors": errors, "n": n}

    max_pen, bad_pairs = 0.0, []
    I, J = near_pairs(P)
    if len(I):
        vals = pair_penetration(P, I, J)
        max_pen = float(max(vals.max(), 0.0))
        bad = np.flatnonzero(vals > tol)
        bad = bad[np.argsort(-vals[bad])]                       # les pires d'abord
        bad_pairs = [(int(I[k]), int(J[k]), float(vals[k])) for k in bad]
        if bad_pairs:
            errors.append(f"{len(bad_pairs)} paire(s) qui se chevauchent (pénétration max {max_pen:.3e})")

    L = container_side(P)
    x0, y0, _, _ = bbox(P)
    return {
        "valid": not errors, "errors": errors, "n": n, "L": L, "score": score(n, L),
        "max_penetration": max_pen, "overlapping_pairs": bad_pairs[:20], "bbox_origin": (x0, y0),
        "grid_L": math.ceil(math.sqrt(n)),
    }


def load_submission(path):
    """Lit un CSV id,n,square_id,x,y,angle -> ({n: P (n,3)}, {n: problème}) (lignes triées par square_id).

    Lecture exacte : chaque nombre est relu au bit près (float_precision="round_trip")."""
    df = pd.read_csv(path, float_precision="round_trip")
    need = {"n", "square_id", "x", "y", "angle"}
    if not need <= set(df.columns):
        raise ValueError(f"colonnes manquantes : {need - set(df.columns)}")
    for c in ("x", "y", "angle"):
        if df[c].dtype == object:                               # tolère un éventuel préfixe 's'
            df[c] = df[c].astype(str).str.lstrip("s").astype(float)
    ns = df["n"].to_numpy(np.int64)
    sid = df["square_id"].to_numpy(np.int64)
    xya = df[["x", "y", "angle"]].to_numpy(np.float64)
    order = np.lexsort((sid, ns))
    ns, sid, xya = ns[order], sid[order], xya[order]
    starts = np.flatnonzero(np.r_[True, ns[1:] != ns[:-1]]) if len(ns) else np.zeros(0, dtype=np.int64)
    ends = np.r_[starts[1:], len(ns)]
    out, problems = {}, {}
    for a, b in zip(starts, ends):
        n = int(ns[a])
        if b - a != n or not np.array_equal(sid[a:b], np.arange(n)):
            problems[n] = f"square_id attendus 0..{n-1}, reçus {b - a} lignes"
        out[n] = xya[a:b].copy()
    return out, problems


def fmt_ranges(ns):
    """[1, 2, 3, 7, 9, 10] -> "1-3, 7, 9-10"."""
    ns, parts, i = sorted(ns), [], 0
    while i < len(ns):
        j = i
        while j + 1 < len(ns) and ns[j + 1] == ns[j] + 1:
            j += 1
        parts.append(str(ns[i]) if i == j else f"{ns[i]}-{ns[j]}")
        i = j + 1
    return ", ".join(parts)


def verify_submission(path, tol=DEFAULT_TOL, verbose=True, detail=None):
    """Vérifie toutes les configurations d'un CSV ; renvoie (tout_valide, {n: résultat}).

    detail : une ligne par n (True) ou seulement les n invalides (False) ; par défaut, toutes les lignes
    s'il y a au plus 60 configurations."""
    configs, problems = load_submission(path)
    detail = len(configs) <= 60 if detail is None else detail
    results, total, ok = {}, 0.0, True
    if verbose:
        print(f"{'n':>4} {'statut':>7} {'L':>12} {'score':>10} {'grille':>6} {'pénétr. max':>12}")
    for n in sorted(configs):
        r = check_config(configs[n], n=n, tol=tol)
        if n in problems:
            r["valid"] = False
            r["errors"].append(problems[n])
        results[n] = r
        ok &= r["valid"]
        if "L" in r:
            total += r["score"]
        if verbose and (detail or not r["valid"]):
            st = "OK" if r["valid"] else "INVALID"
            print(f"{n:4d} {st:>7} {r.get('L', float('nan')):12.6f} {r.get('score', float('nan')):10.6f} "
                  f"{r.get('grid_L', 0):6d} {r.get('max_penetration', float('nan')):12.3e}")
            for e in r["errors"]:
                print("        ->", e)
    if verbose:
        if configs:
            missing = sorted(set(range(1, max(configs) + 1)) - set(configs))
            print(f"\nn présents : {fmt_ranges(configs)}"
                  + (f"  (manquants : {fmt_ranges(missing)})" if missing else ""))
        print(f"{len(results)} configurations, toutes valides : {ok}, somme des scores : {total:.6f}")
    return ok, results


def plot_config(P, title=None, ax=None):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon, Rectangle

    P = np.asarray(P, dtype=np.float64)
    r = check_config(P)
    x0, y0 = r["bbox_origin"]
    L = r["L"]
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 5))
    bad = {i for p in r["overlapping_pairs"] for i in p[:2]}
    for i, c in enumerate(corners(P)):
        ax.add_patch(Polygon(c, closed=True, alpha=0.55, ec="k", fc="tab:red" if i in bad else "tab:blue"))
        if len(P) <= 200:                                       # au-delà, les numéros sont illisibles
            ax.text(*P[i, :2], str(i), ha="center", va="center", fontsize=7)
    ax.add_patch(Rectangle((x0, y0), L, L, fill=False, ec="r", lw=1.5))
    ax.set_xlim(x0 - 0.2, x0 + L + 0.2)
    ax.set_ylim(y0 - 0.2, y0 + L + 0.2)
    ax.set_aspect("equal")
    ax.set_title(title or f"n={r['n']}  L={L:.5f}  score={r['score']:.5f}  {'OK' if r['valid'] else 'INVALIDE'}")
    return ax


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--tol", type=float, default=DEFAULT_TOL)
    ap.add_argument("--plot", type=int, nargs="*", default=[])
    a = ap.parse_args()
    ok, res = verify_submission(a.csv, a.tol)
    if a.plot:
        import matplotlib.pyplot as plt
        cfg, _ = load_submission(a.csv)
        for n in a.plot:
            plot_config(cfg[n])
        plt.show()
    sys.exit(0 if ok else 1)
