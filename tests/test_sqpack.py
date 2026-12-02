"""Tests de sqpack : python -m pytest tests -q   (les tests GPU tournent aussi sur CPU, plus lentement)."""
import math
import os

import numpy as np
import pytest
import torch

from sqpack import geometry as G
from sqpack import search as S
from sqpack import squeeze as Z
from sqpack.seeds import structured_seeds, mutate, _greedy_fill
from sqpack.verify import check_config, load_submission, verify_submission, fmt_ranges

R2 = math.sqrt(2)


# ---------------------------------------------------------------- géométrie
@pytest.mark.parametrize("A, B, expected", [
    ([0, 0, 0], [1, 0, 0], 0.0),                          # côte à côte : contact
    ([0, 0, 0], [0.9, 0, 0], 0.1),                        # recouvrement de 0.1
    ([0, 0, 0], [1, 1, 0], 0.0),                          # contact par un coin
    ([0, 0, 0], [0.5 + R2 / 2, 0, math.pi / 4], 0.0),     # losange posé contre une face
    ([0, 0, 0], [0.5 + R2 / 2 - 0.01, 0, math.pi / 4], 0.01),
    ([0, 0, 0], [3, 0, 0.3], 0.5 + 0.5 * (math.cos(0.3) + math.sin(0.3)) - 3.0),   # loin : séparés
])
def test_penetration_known_cases(A, B, expected):
    pen = G.penetration(np.array([A]), np.array([B]))[0, 0]
    assert pen == pytest.approx(expected, abs=1e-12)


def test_penetration_symmetric_and_pairwise_consistent():
    rng = np.random.default_rng(0)
    P = np.column_stack([rng.uniform(0, 3, (40, 2)), rng.uniform(-3, 3, 40)])
    D = G.penetration(P, P)
    np.testing.assert_allclose(D, D.T, atol=1e-14)
    I, J = np.triu_indices(40, 1)
    np.testing.assert_allclose(G.pair_penetration(P, I, J), D[I, J], atol=1e-14)


def test_torch_and_numpy_agree():
    rng = np.random.default_rng(1)
    P = np.column_stack([rng.uniform(0, 4, (30, 2)), rng.uniform(-3, 3, 30)])
    I, J = np.triu_indices(30, 1)
    ref = G.pair_penetration(P, I, J)
    got = Z.pair_depth(torch.as_tensor(P)[None], torch.as_tensor(I), torch.as_tensor(J))[0].numpy()
    np.testing.assert_allclose(got, ref, atol=1e-14)


def test_neighbor_lists_are_exact():
    """Listes de voisins GPU : mêmes pénétrations que toutes les paires, et is_legal donne le verdict de check_config."""
    rng = np.random.default_rng(7)
    B, n = 6, 40
    P = np.column_stack([rng.uniform(0, 6, (B * n, 2)), rng.uniform(0, math.pi / 2, B * n)]).reshape(B, n, 3)
    valid = np.ones((B, n), bool)
    valid[0, 30:] = False                                                    # carrés fantômes
    Pt, Vt = torch.as_tensor(P), torch.as_tensor(valid)
    nb = Z.neighbor_pairs(Pt, Vt, Z.CONTACT + 1e-9)
    depth = Z.nb_depth(Pt, nb).numpy()
    b, i, j = (x.numpy() for x in nb)
    for k in range(B):
        m = valid[k].sum()
        I, J = np.triu_indices(m, 1)
        full = G.pair_penetration(P[k, :m], I, J)
        over = {(a, c) for a, c, d in zip(I, J, full) if d > -1e-12}         # paires en contact ou qui se chevauchent
        got = {(a, c) for bb, a, c in zip(b, i, j) if bb == k}
        assert over <= got and all(c < m for _, c in got)
        sel = b == k
        np.testing.assert_allclose(sorted(depth[sel]), sorted(G.pair_penetration(P[k], i[sel], j[sel])), atol=1e-14)
    L = torch.full((B,), 7.0, dtype=torch.float64)
    Pt[1, :, :2] = torch.as_tensor(np.column_stack(np.divmod(np.arange(n), 7)) + 0.5, dtype=torch.float64)
    Pt[1, :, 2] = 0.0                                                         # grille : légale
    legal = Z.is_legal(Pt, L, Vt).numpy()
    assert legal[1]
    for k in range(B):
        Q = Pt[k, :valid[k].sum()].numpy()
        h = G.half_extent(Q[:, 2])[:, None]
        inside = ((Q[:, :2] - h >= 0) & (Q[:, :2] + h <= 7.0)).all()
        assert legal[k] == (check_config(Q, tol=0.0)["valid"] and inside)


def test_squeeze_is_float64_by_default():
    import inspect
    assert Z.FINE["dtype"] == torch.float64
    assert inspect.signature(Z.squeeze).parameters["dtype"].default == torch.float64


def test_near_pairs_finds_every_overlap():
    """Le test restreint aux paires proches donne le même verdict que le test de toutes les paires."""
    rng = np.random.default_rng(2)
    for _ in range(20):
        P = np.column_stack([rng.uniform(0, 6, (60, 2)), rng.uniform(0, math.pi / 2, 60)])
        I, J = np.triu_indices(60, 1)
        full = G.pair_penetration(P, I, J)
        r = check_config(P)
        assert r["max_penetration"] == pytest.approx(max(full.max(), 0.0), abs=1e-15)
        assert len(r["errors"]) == int((full > 1e-9).any())


def test_grid_is_legal():
    for n in (1, 2, 5, 17, 100):
        r = check_config(G.grid_solution(n), n=n)
        assert r["valid"] and r["L"] == math.ceil(math.sqrt(n))


def test_check_config_rejects_overlap_and_wrong_count():
    P = np.array([[0.5, 0.5, 0.0], [1.2, 0.5, 0.0]])
    r = check_config(P, n=2)
    assert not r["valid"] and r["overlapping_pairs"][0][:2] == (0, 1)
    assert not check_config(P, n=3)["valid"]
    assert not check_config(np.array([[0, 0, np.nan]]))["valid"]


# ---------------------------------------------------------------- fichiers
def _write_csv(path, rows):
    with open(path, "w") as f:
        f.write("id,n,square_id,x,y,angle\n")
        for k, r in enumerate(rows):
            f.write(f"{k}," + ",".join(map(str, r)) + "\n")


def test_load_submission_exact_and_prefix(tmp_path):
    x = 0.1 + 0.2                                        # 0.30000000000000004 : doit revenir au bit près
    p = tmp_path / "a.csv"
    _write_csv(p, [(2, 1, f"s{x!r}", "s0.5", "s0.0"), (2, 0, "s0.5", "s0.5", "s0.0")])
    cfg, problems = load_submission(p)
    assert problems == {}
    assert cfg[2][0, 0] == 0.5 and cfg[2][1, 0] == x     # trié par square_id, relu exactement


def test_load_submission_reports_bad_ids(tmp_path):
    p = tmp_path / "b.csv"
    _write_csv(p, [(2, 0, 0.5, 0.5, 0.0), (2, 0, 1.5, 0.5, 0.0)])
    ok, res = verify_submission(p, verbose=False)
    assert not ok and not res[2]["valid"]


def test_fmt_ranges():
    assert fmt_ranges([5, 1, 2, 3, 9, 10]) == "1-3, 5, 9-10"
    assert fmt_ranges([]) == ""


def test_parse_ns():
    assert S.parse_ns("2-4,7") == [2, 3, 4, 7]
    assert S.parse_ns(28) == [28]
    assert S.parse_ns([5, 5, 3]) == [3, 5]
    assert S.parse_ns("todo") == S.todo_candidates()
    assert S.todo_candidates()[:3] == [2, 3, 4] and 324 in S.todo_candidates() and 2043 in S.todo_candidates()


def test_known_table():
    from sqpack.known import known_L, is_proven
    assert known_L(5) == pytest.approx(2 + R2 / 2, abs=1e-13)
    assert known_L(28) == pytest.approx(5.82444461667405)          # record de décembre 2025
    assert known_L(12) == 4.0 and known_L(324) == 18.0              # n <= 324 non listé : la grille
    assert known_L(401) is None                                     # au-delà : non documenté
    assert is_proven(10) and is_proven(16) and not is_proven(11) and not is_proven(28)


def test_conjecture_and_proofs():
    from sqpack import known as K
    assert K.is_proven(959) and K.is_proven(960) and not K.is_proven(958)          # 31²−2, 31²−1 (Nagamochi)
    for n in (60, 61, 77, 78, 95, 96, 97, 946, 958):                               # a²−⌊a/2⌋ <= n < a², non prouvés
        assert K.is_conjectured(n) and K.is_optimal(n)
    for n in (12, 20, 30, 59, 90, 110, 945, 1000):                                 # hors plage (90, 110 : côté < a connu)
        assert not K.is_conjectured(n) and not K.is_optimal(n)
    assert not K.is_conjectured(13) and K.is_optimal(13)                           # prouvé, pas conjecturé
    assert not K.CONJECTURE_REFUTED                                                # aucun record publié ne la contredit
    assert K.known_L(958) == 31.0 and K.known_L(1000) is None
    assert K.known_L(110) == pytest.approx(10.99679327401957)


def test_is_solved_requires_an_optimum():
    assert S.is_solved(6, 3.0) and not S.is_solved(10, 3.71)
    assert not S.is_solved(28, 5.8244446)                # record publié mais non prouvé : on peut le battre
    assert S.is_solved(60, 8.0) and not S.is_solved(30, 6.0)                       # 60 = 8²−4 : conjecture ; 30 : non
    assert not S.is_solved(95, 9.99) and S.is_counterexample(95, 9.99)             # côté < 10 réfuterait la conjecture
    assert S.optimum_status(13) == "prouvé" and S.optimum_status(60, 8.0) == "conjecturé"
    assert S.optimum_status(95, 9.99) == "contre-ex." and S.optimum_status(90, 9.994) == ""
    assert S.is_behind(28, 5.83) and not S.is_behind(28, 5.80) and not S.is_behind(401, 30.0)


# ---------------------------------------------------------------- graines et archive
def test_seeds_are_inside_the_box():
    rng = np.random.default_rng(3)
    for n in (5, 17, 28):
        seeds = structured_seeds(n, 30, rng, L_best=math.ceil(math.sqrt(n)))
        assert len(seeds) == 30
        for P, L in seeds:
            h = G.half_extent(P[:, 2])
            assert P.shape == (n, 3)
            assert (P[:, :2] - h[:, None] >= -1e-9).all() and (P[:, :2] + h[:, None] <= L + 1e-9).all()


def test_greedy_fill_keeps_gap():
    rng = np.random.default_rng(4)
    cands = np.column_stack([rng.uniform(0, 5, (300, 2)), rng.uniform(0, math.pi / 2, 300)])
    out = _greedy_fill([], cands, 5.0, gap=1e-3)
    pen = G.penetration(out, out)
    np.fill_diagonal(pen, -np.inf)
    assert len(out) > 5 and pen.max() <= -1e-3 + 1e-12


def test_mutate_stays_in_box():
    rng = np.random.default_rng(5)
    P0 = G.grid_solution(17)
    for _ in range(50):
        P, L = mutate(P0, 5.0, rng, strength=1.5)
        h = G.half_extent(P[:, 2])
        assert (P[:, :2] >= h[:, None] - 1e-12).all() and (P[:, :2] <= L - h[:, None] + 1e-12).all()


@pytest.mark.parametrize("kind", ["bruit", "amas", "orientation", "deplacement"])
def test_mutate_reports_kind_and_moved_squares(kind):
    rng = np.random.default_rng(7)
    P0 = G.grid_solution(17)
    P, L, inf = mutate(P0, 5.0, rng, kind=kind, info=True)
    assert inf["kind"] == kind and inf["scale"] >= 1.0 and L == pytest.approx(5.0 * inf["scale"])
    still = np.setdiff1d(np.arange(17), inf["moved"])
    ghost = P0.copy(); ghost[:, :2] *= inf["scale"]
    np.testing.assert_allclose(P[still], ghost[still], atol=1e-12)  # seuls les carrés annoncés ont bougé
    with pytest.raises(ValueError):
        mutate(P0, 5.0, rng, kind="inconnue")


def test_archive_keeps_best_and_rejects_invalid():
    a = S.Archive(k=2)
    assert a.offer(5, G.grid_solution(5))
    assert not a.offer(5, np.array([[0.5, 0.5, 0.0]] * 5))          # chevauchement
    assert not a.offer(5, G.grid_solution(5))                       # doublon (même L)
    assert a.best(5)[1] == 3.0


def _optimal_5():
    """Empilement optimal de 5 carrés : 4 dans les coins, 1 à 45° au centre (L = 2 + √2/2)."""
    L = 2 + R2 / 2
    return np.array([[0.5, 0.5, 0], [L - 0.5, 0.5, 0], [0.5, L - 0.5, 0], [L - 0.5, L - 0.5, 0],
                     [L / 2, L / 2, math.pi / 4]])


def test_locked_archive_refuses_everything():
    a = S.Archive(k=4)
    P = G.grid_solution(5)[::-1].copy()
    a.lock(5, P)
    assert 5 in a.locked and np.array_equal(a.best(5)[0], P)
    assert check_config(_optimal_5(), n=5)["valid"]
    assert not a.offer(5, _optimal_5())                             # même meilleure : refusée
    assert np.array_equal(a.best(5)[0], P) and len(a.el[5]) == 1
    with pytest.raises(ValueError):
        a.lock(6, np.zeros((6, 3)))                                 # on ne verrouille pas une config invalide


def test_chunks_respect_budget_and_cover_all():
    items = [(n, None, None) for n in [30, 2, 124, 5, 124, 30]]
    chunks = list(S._chunks(items, max_pairs=8000))
    assert sorted(b for c in chunks for b in c) == list(range(len(items)))
    for c in chunks:
        nmax = max(items[b][0] for b in c)
        assert len(c) == 1 or len(c) * nmax * (nmax - 1) // 2 <= 8000


def test_seed_fraction_is_bounded_across_runs(monkeypatch):
    """La part de graines reste dans [0.25, 0.8] même si run() est appelé plusieurs fois."""
    s = S.Search([5], pop=8, seed=0)
    fracs = []
    monkeypatch.setattr(s, "step", lambda frac, verbose=True: fracs.append(frac))
    s.run(4); s.run(4)
    assert min(fracs) == pytest.approx(0.25) and max(fracs) == pytest.approx(0.8)


# ---------------------------------------------------------------- resserrage (GPU si disponible)
def test_squeeze_returns_legal_configs():
    rng = np.random.default_rng(6)
    items = [(n, P, L) for n in (5, 10) for P, L in structured_seeds(n, 4, rng, L_best=float(math.ceil(math.sqrt(n))))]
    res = S.squeeze_batch(items, iters=15, inner=60, max_pairs=60)   # petit budget : plusieurs appels GPU
    assert [n for n, _, _ in res] == [n for n, _, _ in items]
    finite = [(n, P, L) for n, P, L in res if math.isfinite(L)]
    assert finite
    for n, P, L in finite:
        r = check_config(P, n=n, tol=0.0)
        assert r["valid"] and r["L"] == pytest.approx(L, abs=1e-9)


def test_run_end_to_end_never_degrades(tmp_path):
    out, backup = str(tmp_path / "sub.csv"), str(tmp_path / "best.csv")
    s1 = S.run([5, 9], gens=1, pop=8, out=out, backup=backup, seed=0, verbose=False)
    ok, res = verify_submission(out, verbose=False)
    assert ok and set(res) == {5, 9}
    L5 = res[5]["L"]
    assert L5 <= 3.0
    st = s1.mutation_stats()                                                       # suivi des mutations
    assert st["essais"].sum() == 8 and (st["legalises"] <= st["essais"]).all()
    for r in s1.lineage:
        assert r["n"] == 5 and r["L_after"] < r["L_before"] and r["result"].shape == (5, 3)
    mtime = os.path.getmtime(backup)
    s2 = S.run([5], gens=0, pop=8, out=out, backup=backup, seed=1, verbose=False)   # rien de neuf
    assert verify_submission(out, verbose=False)[1][5]["L"] <= L5
    if s2.archive.best(5)[1] >= L5 - 1e-12:
        assert os.path.getmtime(backup) == mtime                                    # fichier inchangé


def _write_cfgs(path, cfgs):
    lines, rid = ["id,n,square_id,x,y,angle"], 0
    for n in sorted(cfgs):
        for i, (x, y, a) in enumerate(cfgs[n].tolist()):
            lines.append(f"{rid},{n},{i},{x!r},{y!r},{a!r}")
            rid += 1
    with open(path, "w", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


def test_run_never_changes_locked_configs(tmp_path):
    """6 (prouvé) et 60 (conjecture) sont à l'optimum : run() ne les cherche pas et les réécrit au bit près,
    même dans un ordre de carrés différent de la grille de l'archive, alors que le fichier est réécrit (n=5 ajouté)."""
    out, backup = str(tmp_path / "sub.csv"), str(tmp_path / "best.csv")
    rng = np.random.default_rng(0)
    cfgs = {n: G.grid_solution(n)[rng.permutation(n)] for n in (6, 60)}
    cfgs[6][:, 0] = 3.0 - cfgs[6][:, 0]                                             # symétrie : autre config, même L
    _write_cfgs(out, cfgs)
    _write_cfgs(backup, cfgs)
    s = S.run([5, 6, 60], gens=1, pop=8, out=out, backup=backup, seed=0, verbose=False)
    assert {6, 60} <= s.archive.locked and 5 not in s.archive.locked
    assert s.ns == [5]
    for p in (out, backup):
        cfg, _ = load_submission(p)
        assert set(cfg) == {5, 6, 60}
        for n in (6, 60):
            assert np.array_equal(cfg[n], cfgs[n])
    assert s.table().set_index("n").loc[60, "optimum"] == "conjecturé"


def test_write_verified_detects_a_changed_locked_config(tmp_path, monkeypatch):
    path = str(tmp_path / "sub.csv")
    P = G.grid_solution(6)[::-1].copy()
    _write_cfgs(path, {6: P})
    before = open(path).read()
    s = S.Search([6], pop=8, seed=0)
    s.archive.lock(6, G.grid_solution(6))
    monkeypatch.setattr(s, "write", lambda p, sg=False, fixed=None: S.Search.write(s, p, sg))   # ignore fixed
    with pytest.raises(RuntimeError, match="verrouillée"):
        S.write_verified(s, path, fixed={6: P})
    assert open(path).read() == before                                              # fichier d'origine intact


# ---------------------------------------------------------------- visualisation des mutations
def test_show_mutations_and_lineage_draw(monkeypatch):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sqpack import plot
    monkeypatch.setattr(plt, "show", lambda: None)
    trials = plot.show_mutations(G.grid_solution(10), squeeze=False, seed=0, repeat=2)
    assert [t["kind"] for t in trials] == ["bruit", "bruit", "amas", "amas", "orientation", "orientation",
                                            "deplacement", "deplacement"]
    s = S.Search([10], pop=4, seed=0)
    plot.show_lineage(s)                                                    # aucun record : message, pas d'erreur
    P0 = G.grid_solution(10)
    s.lineage.append(dict(gen=0, n=10, origin="mutation", kind="amas", L_before=4.0, L_after=3.9, parent=P0,
                          parent_L=4.0, moved=np.array([1, 2]), start=P0 * [1.02, 1.02, 1], start_L=4.08,
                          result=P0))
    s.lineage.append(dict(gen=1, n=10, origin="graine", kind="bande", L_before=3.9, L_after=3.8, parent=None,
                          parent_L=None, moved=None, start=P0, start_L=4.2, result=P0))
    plot.show_lineage(s, n=10)
    plt.close("all")


def test_greedy_fill_accepts_touching_lattice_cells():
    """Régression : des cases unitaires adjacentes (exactement en contact) doivent toutes être acceptées."""
    k = 5
    cells = np.array([[i + 0.5, j + 0.5, 0.0] for i in range(k) for j in range(k)])
    assert len(_greedy_fill([], cells, float(k))) == k * k


def test_structured_seeds_are_really_structured():
    rng = np.random.default_rng(8)
    kinds = [k for _, _, k in structured_seeds(17, 40, rng, L_best=5.0, with_kind=True)]
    assert kinds.count("bande") + kinds.count("bloc") >= 20         # et non 100 % « aleatoire »
