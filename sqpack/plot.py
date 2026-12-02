"""Visualisation des solutions et des mutations."""
import math

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon, Rectangle

from .geometry import corners, container_side, bbox, near_pairs, pair_penetration
from .paths import SUBMISSION, BACKUP
from .verify import load_submission, plot_config, check_config

BLUE, ORANGE, RED, GREEN = "tab:blue", "tab:orange", "tab:red", "tab:green"
LEGEND = "orange : carrés modifiés par la mutation   rouge : chevauchement   pointillés : place avant mutation"


def show(P, ax=None, title=None):
    """Trace une configuration (n,3). Les carrés qui se chevauchent sont en rouge."""
    return plot_config(P, title=title, ax=ax)


def show_file(path=SUBMISSION, ns=None, cols=4, size=3.5):
    """Trace les configurations d'un CSV de soumission (toutes, ou seulement `ns`)."""
    cfg, _ = load_submission(path)
    ns = sorted(cfg) if ns is None else [n for n in ns if n in cfg]
    if not ns:
        print("aucune configuration à afficher")
        return
    rows = math.ceil(len(ns) / cols)
    fig, axs = plt.subplots(rows, cols, figsize=(cols * size, rows * size), squeeze=False)
    for ax in axs.flat:
        ax.set_axis_off()
    for ax, n in zip(axs.flat, ns):
        ax.set_axis_on()
        plot_config(cfg[n], ax=ax)
    fig.tight_layout()
    plt.show()


# ------------------------------------------------------------------ mutations
def draw(ax, P, title="", highlight=(), ghost=None, box=None, title_color="k"):
    """Trace P sur ax. highlight : carrés modifiés (orange) ; chevauchements en rouge.

    ghost : positions avant modification (même forme que P), tracées en pointillés sous les carrés modifiés,
    avec une flèche de l'ancien au nouveau centre. box : côté de la boîte [0, box]² ; par défaut, le plus
    petit carré englobant."""
    P = np.asarray(P, dtype=np.float64)
    hl = set(int(i) for i in highlight)
    I, J = near_pairs(P)
    k = pair_penetration(P, I, J) > 1e-9
    bad = set(I[k].tolist()) | set(J[k].tolist())       # carrés qui chevauchent un voisin
    if ghost is not None:
        for i, c in enumerate(corners(np.asarray(ghost))):
            if i in hl:
                ax.add_patch(Polygon(c, closed=True, fill=False, ec="0.45", ls="--", lw=0.8))
    for i, c in enumerate(corners(P)):
        fc = RED if i in bad else ORANGE if i in hl else BLUE
        ax.add_patch(Polygon(c, closed=True, alpha=0.6 if i in hl or i in bad else 0.45, ec="k", lw=0.6, fc=fc))
    if ghost is not None:
        for i in hl:
            a, b = ghost[i, :2], P[i, :2]
            if np.hypot(*(b - a)) > 0.03:
                ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="->", color="k", lw=0.8))
    if box is None:
        x0, y0, _, _ = bbox(P)
        L = container_side(P)
    else:
        x0 = y0 = 0.0
        L = box
    ax.add_patch(Rectangle((x0, y0), L, L, fill=False, ec="k", lw=1.2))
    ax.set_xlim(x0 - 0.3, x0 + L + 0.3)
    ax.set_ylim(y0 - 0.3, y0 + L + 0.3)
    ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(title, fontsize=9, color=title_color)
    return ax


def _best_config(n, paths=(SUBMISSION, BACKUP)):
    """Meilleure configuration valide de n parmi les fichiers (grille si aucune)."""
    from .geometry import grid_solution
    best = (grid_solution(n), float(math.ceil(math.sqrt(n))))
    for p in paths:
        try:
            cfg, _ = load_submission(p)
        except FileNotFoundError:
            continue
        if n in cfg:
            r = check_config(cfg[n], n=n)
            if r["valid"] and r["L"] < best[1]:
                best = (cfg[n], r["L"])
    return best


def show_mutations(config, kinds=None, repeat=1, squeeze=True, strength=1.0, seed=None, size=3.0):
    """Montre l'effet de chaque type de mutation sur une configuration, puis le résultat du resserrage.

    config : n (meilleure configuration de submission.csv / best.csv) ou tableau (n,3).
    kinds  : types à montrer (défaut : tous, voir sqpack.seeds.MUTATIONS) ; repeat : tirages par type.
    squeeze=False : n'affiche que les configurations mutées (pas de GPU).
    Ligne 1 : configuration mutée (orange = carrés modifiés, pointillés = ancienne place, rouge = chevauchement).
    Ligne 2 : après resserrage (titre vert si mieux que le départ).
    Renvoie la liste des essais (dict : kind, moved, mutated, L_box, result, L)."""
    from .seeds import MUTATIONS, mutate
    if isinstance(config, (int, np.integer)):
        P0, L0 = _best_config(int(config))
    else:
        P0 = np.asarray(config, dtype=np.float64)
        L0 = check_config(P0)["L"]
    x0, y0, _, _ = bbox(P0)
    P0 = P0 - np.array([x0, y0, 0.0])                  # boîte [0, L0]² comme dans la recherche
    n = len(P0)
    rng = np.random.default_rng(seed)
    kinds = list(MUTATIONS) if kinds is None else [kinds] if isinstance(kinds, str) else list(kinds)
    trials = []
    for k in kinds:
        for _ in range(repeat):
            P, L, inf = mutate(P0, L0, rng, strength=strength, kind=k, info=True)
            trials.append(dict(kind=k, moved=inf["moved"], scale=inf["scale"], mutated=P, L_box=L))
    if squeeze:
        from .search import squeeze_batch
        for t, (_, P, L) in zip(trials, squeeze_batch([(n, t["mutated"], t["L_box"]) for t in trials])):
            t["result"], t["L"] = P, L

    rows = 2 if squeeze else 1
    cols = 1 + len(trials)
    fig, axs = plt.subplots(rows, cols, figsize=(cols * size, rows * size), squeeze=False)
    draw(axs[0, 0], P0, f"départ  n={n}\nL={L0:.5f}", box=L0)
    if squeeze:
        axs[1, 0].set_axis_off()
        axs[1, 0].text(0.5, 0.5, "après\nresserrage", ha="center", va="center", fontsize=11)
    for j, t in enumerate(trials, start=1):
        ghost = P0.copy()
        ghost[:, :2] *= t["scale"]                       # mutate desserre d'abord la boîte de ce facteur
        I, J = near_pairs(t["mutated"])
        n_bad = int((pair_penetration(t["mutated"], I, J) > 1e-9).sum())
        draw(axs[0, j], t["mutated"], f"{t['kind']} : {len(t['moved'])} carré(s)\nboîte ×{t['scale']:.3f}"
             + (f", {n_bad} chevauch." if n_bad else ""), highlight=t["moved"], ghost=ghost, box=t["L_box"])
        if squeeze:
            if math.isfinite(t["L"]):
                d = t["L"] - L0
                draw(axs[1, j], t["result"], f"L={t['L']:.5f}\n({d:+.5f})", highlight=t["moved"],
                     title_color=GREEN if d < -1e-9 else "k")
            else:
                axs[1, j].set_axis_off()
                axs[1, j].text(0.5, 0.5, "non légalisée", ha="center", va="center", color=RED)
    fig.suptitle(LEGEND, fontsize=9, color="0.3")
    fig.tight_layout()
    plt.show()
    return trials


def show_lineage(s, n=None, last=6, size=3.0):
    """Montre d'où viennent les records d'une recherche (objet renvoyé par run()) : pour chacun, l'élite de
    départ, la configuration mutée (ou la graine) avant resserrage, et le résultat.

    n : seulement ce n ; last : les `last` derniers records."""
    recs = [r for r in s.lineage if n is None or r["n"] == n][-last:]
    if not recs:
        print("aucun record enregistré" + ("" if n is None else f" pour n={n}")
              + " (les records apparaissent quand une génération bat le meilleur L de l'archive)")
        return
    fig, axs = plt.subplots(len(recs), 3, figsize=(3 * size, len(recs) * size), squeeze=False)
    for row, r in zip(axs, recs):
        head = f"n={r['n']}  gén {r['gen']}  {r['origin']} : {r['kind']}"
        if r["parent"] is not None:
            draw(row[0], r["parent"], f"{head}\nélite de départ  L={r['parent_L']:.5f}")
        else:
            row[0].set_axis_off()
            row[0].text(0.5, 0.5, f"{head}\n(graine neuve, sans parent)", ha="center", va="center", fontsize=9)
        ghost = None
        if r["parent"] is not None and r["moved"] is not None:
            ghost = r["parent"].copy()                    # mutate desserre la boîte d'un facteur start_L/parent_L
            ghost[:, :2] *= r["start_L"] / r["parent_L"]
        moved = () if r["moved"] is None else r["moved"]
        draw(row[1], r["start"], f"avant resserrage  (boîte {r['start_L']:.4f})", highlight=moved, ghost=ghost,
             box=r["start_L"])
        draw(row[2], r["result"], f"record  L={r['L_after']:.5f}\n({r['L_after'] - r['L_before']:+.5f})",
             highlight=moved, title_color=GREEN)
    fig.suptitle(LEGEND, fontsize=9, color="0.3")
    fig.tight_layout()
    plt.show()
