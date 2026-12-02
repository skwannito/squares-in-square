"""Recherche évolutive : graines structurées + mutations d'élites -> resserrage GPU -> archive vérifiée.

Depuis Python / un notebook :
    from sqpack import run
    s = run("2-30", gens=15)          # les n optimaux (prouvés ou conjecturés) déjà atteints sont verrouillés
    s = run("todo", gens=15)          # seulement les n en retard sur le record publié (known.py)
    s = run("2-30", gens=0)           # polissage seul des solutions existantes

En ligne de commande (depuis la racine du projet) :
    python -m sqpack --ns 2-30 --gens 15
    python -m sqpack --ns 28 --gens 20 --pop 512 --seed 1

Le résultat est toujours fusionné avec la sauvegarde `sqpack/best.csv` et avec le fichier de sortie :
relancer ne peut jamais dégrader la soumission, qui n'est remplacée qu'après une vérification exacte.
Les n qui ont atteint leur optimum (known.is_optimal) sont verrouillés : ni cherchés, ni polis, et leur
configuration est réécrite au bit près dans chaque fichier (vérifié avant de remplacer le fichier).
Ctrl-C (ou une erreur) pendant la recherche n'efface rien : ce qui a été trouvé est vérifié puis sauvegardé.
"""
import argparse
import math
import os
import time

import numpy as np
import pandas as pd
import torch

from .known import known_L, is_proven, is_conjectured, is_optimal, KNOWN_L, TRIVIAL_UP_TO
from .paths import ROOT, SUBMISSION, BACKUP
from .seeds import grid, structured_seeds, mutate
from .squeeze import squeeze, DT, FINE
from .verify import check_config, load_submission, verify_submission, fmt_ranges

SOLVED_TOL = 1e-6        # écart au record en dessous duquel on considère le record atteint
MAX_PAIRS = 64_000_000   # instances × n(n-1)/2 par appel GPU : paires examinées à chaque construction des listes
                         # de voisins (faite par blocs, la mémoire reste bornée ; le calcul par pas est en O(n))


def is_perfect_square(n):
    return math.isqrt(n) ** 2 == n


def is_solved(n, L):
    """Vrai si n est optimal et que L atteint cet optimum (à SOLVED_TOL près) : n n'est plus cherchée et sa
    configuration est verrouillée.

    Optimal : prouvé, ou grille supposée optimale par la conjecture C(a²−⌊a/2⌋) = … = C(a²) = a (known.py). Pour une
    n de la conjecture, L < a est un contre-exemple : elle n'est alors pas verrouillée. Un record publié mais non
    prouvé ne suffit pas : il peut être battu."""
    if not is_optimal(n):
        return False
    K = known_L(n)
    if is_proven(n):
        return L <= K + SOLVED_TOL
    return abs(L - K) <= SOLVED_TOL


def is_counterexample(n, L):
    """Vrai si L réfute la conjecture pour n (n de la conjecture et L < a)."""
    return is_conjectured(n) and L < known_L(n) - SOLVED_TOL


def optimum_status(n, L=None):
    """"prouvé", "conjecturé", "contre-ex." (L réfute la conjecture) ou ""."""
    if is_proven(n):
        return "prouvé"
    if is_conjectured(n):
        return "contre-ex." if L is not None and is_counterexample(n, L) else "conjecturé"
    return ""


def is_behind(n, L):
    """Vrai si L est au-dessus du record publié pour n (n documenté dans known.py)."""
    K = known_L(n)
    return K is not None and L > K + SOLVED_TOL


def todo_candidates():
    """Tous les n documentés dans known.py (2..TRIVIAL_UP_TO et les grands n listés)."""
    return sorted(set(range(2, TRIVIAL_UP_TO + 1)) | set(KNOWN_L))


def _rel(p):
    try:
        r = os.path.relpath(p, ROOT)
    except ValueError:                                   # autre lecteur sous Windows
        return p
    return p if r.startswith("..") else r


class Archive:
    """n -> liste triée des k meilleures configurations distinctes, toutes vérifiées exactement.

    Une n verrouillée (lock) garde une seule configuration, que plus rien ne remplace."""

    def __init__(self, k=12):
        self.k, self.el, self.locked = k, {}, set()

    def offer(self, n, P, src="", checked=None):
        """Ajoute P si elle est valide et parmi les k meilleures. `checked` : résultat de check_config déjà calculé."""
        if n in self.locked:                             # optimum atteint : configuration figée
            return False
        r = checked if checked is not None else check_config(P, n=n)
        if not r["valid"]:
            return False
        L = r["L"]
        lst = self.el.setdefault(n, [])
        if len(lst) >= self.k and L >= lst[-1][1] - 1e-12:
            return False
        if any(abs(e[1] - L) < 1e-9 for e in lst):
            return False
        lst.append((np.asarray(P, dtype=np.float64), L, src))
        lst.sort(key=lambda e: e[1])
        del lst[self.k:]
        return True

    def lock(self, n, P=None, src=None):
        """Fige n sur P (par défaut, sa meilleure configuration actuelle) : offer() refusera toute autre configuration."""
        if P is None:
            P, L, src0 = self.el[n][0]
        else:
            r = check_config(P, n=n)
            if not r["valid"]:
                raise ValueError(f"configuration invalide pour n={n} : impossible de la verrouiller")
            L, src0 = r["L"], ""
        self.el[n] = [(np.asarray(P, dtype=np.float64), L, src or src0)]
        self.locked.add(n)

    def best(self, n):
        return self.el[n][0]

    def score(self, ns):
        return sum(self.best(n)[1] / math.sqrt(n) - 1 for n in ns)


def _chunks(items, max_pairs):
    """Indices des items regroupés par n croissant, chaque groupe tenant dans le budget de paires."""
    chunk = []
    for b in sorted(range(len(items)), key=lambda b: items[b][0]):
        n = items[b][0]                                  # trié : n est le plus grand du groupe
        if chunk and (len(chunk) + 1) * (n * (n - 1) // 2) > max_pairs:
            yield chunk
            chunk = []
        chunk.append(b)
    if chunk:
        yield chunk


def squeeze_batch(items, max_pairs=MAX_PAIRS, **kw):
    """items : liste de (n, P (n,3), L). Resserre tout sur GPU et renvoie [(n, P, L)] dans le même ordre.

    Les items sont triés par n et découpés selon un budget de paires (MAX_PAIRS) : un batch ne mélange que des n
    proches (peu de carrés fantômes) et la construction des listes de voisins reste rapide pour les grands n.
    Tout est en float64 ; les configurations renvoyées sont légales en float64."""
    out = [None] * len(items)
    for idx in _chunks(items, max_pairs):
        nmax = items[idx[-1]][0]
        P = torch.zeros(len(idx), nmax, 3, dtype=DT)
        V = torch.zeros(len(idx), nmax, dtype=torch.bool)
        L = torch.empty(len(idx), dtype=DT)
        for r, b in enumerate(idx):
            n, Q, l = items[b]
            P[r, :n] = torch.as_tensor(np.asarray(Q), dtype=DT)
            P[r, n:, 0] = 1e3 + 5.0 * torch.arange(nmax - n, dtype=DT)
            V[r, :n] = True
            L[r] = l
        q, l, _ = squeeze(P, L, V, **kw)
        q, l = q.cpu().numpy(), l.cpu().numpy()
        for r, b in enumerate(idx):
            n = items[b][0]
            out[b] = (n, q[r, :n].copy(), float(l[r]))
    return out


class Search:
    """ns : toutes les n gardées dans l'archive (et écrites) ; search : celles sur lesquelles on cherche
    (par défaut toutes, hors carrés parfaits pour lesquels la grille est optimale).

    Verrou : s.lock_solved() fige les n qui ont atteint leur optimum (s.archive.locked) ; elles ne sont plus
    cherchées, polies ni remplacées. run() l'appelle juste après avoir chargé les fichiers.

    Suivi des mutations :
      s.lineage            liste des records, avec l'élite de départ, la configuration mutée (ou la graine)
                           avant resserrage et le résultat ; à afficher avec sqpack.show_lineage(s) ;
      s.mutation_stats()   tableau par type de mutation / de graine : essais, légalisés, élites, records."""

    def __init__(self, ns, search=None, pop=128, elite_k=12, seed_frac=(0.8, 0.25), seed=None, near_frac=0.5):
        self.all_ns = sorted(set(ns) | set(search or ()))
        self._all = set(self.all_ns)
        self.ns = [n for n in (self.all_ns if search is None else search) if not is_perfect_square(n)]
        self.pop, self.seed_frac, self.near_frac = pop, seed_frac, near_frac
        if seed is None:                                 # nouvelle graine à chaque lancement (affichée par run)
            seed = int(np.random.SeedSequence().entropy % 2**31)
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.archive = Archive(elite_k)
        for n in self.all_ns:
            self.archive.offer(n, grid(n), "grid")
        self.gen, self.history = 0, []
        self.lineage, self.stats = [], {}

    def extend(self, ns):
        """Ajoute des n à l'archive (partant de la grille)."""
        for n in ns:
            if n not in self._all:
                self._all.add(n)
                self.archive.offer(n, grid(n), "grid")
        self.all_ns = sorted(self._all)

    def lock_solved(self, prefer=()):
        """Verrouille chaque n dont la meilleure configuration atteint l'optimum (is_solved).

        prefer : dicts {n: P} essayés dans l'ordre pour choisir la configuration figée (celles des fichiers, pour
        qu'elles soient conservées telles quelles) ; à défaut, la meilleure de l'archive. Renvoie les n verrouillées."""
        new = []
        for n in self.all_ns:
            if n in self.archive.locked or not is_solved(n, self.archive.best(n)[1]):
                continue
            P = next((d[n] for d in prefer if n in d), None)
            self.archive.lock(n, P, src="verrouillé")
            new.append(n)
        self.ns = self._searchable(self.ns)
        return new

    def _searchable(self, ns):
        return [n for n in ns if n not in self.archive.locked]

    def _stat(self, origin, kind, field, k=1):
        st = self.stats.setdefault((origin, kind), dict(essais=0, legalises=0, elites=0, records=0))
        st[field] += k

    def mutation_stats(self):
        """Efficacité de chaque type de mutation et de graine depuis la création de la recherche."""
        rows = [dict(origine=o, type=k, **v) for (o, k), v in self.stats.items()]
        df = pd.DataFrame(rows, columns=["origine", "type", "essais", "legalises", "elites", "records"])
        if len(df):
            df["records_pour_1000"] = (1000 * df["records"] / df["essais"]).round(2)
        return df.sort_values(["origine", "type"]).reset_index(drop=True)

    def add(self, cfg, src):
        """Propose des configurations {n: P} à l'archive.

        Renvoie (nb valides, nb qui battent le meilleur de l'archive, {n: L} des configurations valides)."""
        valid, improved, Ls = 0, 0, {}
        for n, P in cfg.items():
            if n not in self._all:
                continue
            r = check_config(P, n=n)
            if not r["valid"]:
                continue
            valid += 1
            Ls[n] = r["L"]
            before = self.archive.best(n)[1]
            improved += self.archive.offer(n, P, src, checked=r) and r["L"] < before - 1e-12
        return valid, improved, Ls

    def load(self, path):
        cfg, _ = load_submission(path)
        return self.add(cfg, os.path.basename(path))

    def step(self, frac=0.5, verbose=True):
        """Une génération : pop candidats par n, dont une fraction `frac` de graines neuves et le reste en mutations."""
        t0 = time.time()
        ns = self._searchable(self.ns)                   # jamais les n verrouillées
        items, meta = [], []                             # meta : d'où vient chaque candidat
        for n in ns:
            n_seed = int(round(self.pop * frac))
            L_best = self.archive.best(n)[1]
            for P, L, kind in structured_seeds(n, n_seed, self.rng, L_best=L_best, near_frac=self.near_frac,
                                               with_kind=True):
                items.append((n, P, L))
                meta.append(dict(origin="graine", kind=kind, parent=None, parent_L=None, moved=None))
            el = self.archive.el[n]
            for _ in range(self.pop - n_seed):
                # biais vers la meilleure élite, mais on garde de la diversité
                e = el[min(int(self.rng.exponential(2.0)), len(el) - 1)]
                P, L, inf = mutate(e[0], e[1], self.rng, strength=self.rng.uniform(0.3, 1.5), info=True)
                items.append((n, P, L))
                meta.append(dict(origin="mutation", kind=inf["kind"], parent=e[0], parent_L=e[1],
                                 moved=inf["moved"]))
        res = squeeze_batch(items) if items else []
        before = {n: self.archive.best(n)[1] for n in ns}
        by_n = {}
        for b, ((n, P, L), m) in enumerate(zip(res, meta)):
            self._stat(m["origin"], m["kind"], "essais")
            if math.isfinite(L):
                self._stat(m["origin"], m["kind"], "legalises")
                by_n.setdefault(n, []).append((L, b, P))
        for n, lst in by_n.items():
            lst.sort(key=lambda t: t[0])
            for L, b, P in lst[: self.archive.k]:
                m = meta[b]
                if self.archive.offer(n, P, f"{m['origin']}:{m['kind']}@g{self.gen}"):
                    self._stat(m["origin"], m["kind"], "elites")
            L, b, P = lst[0]
            if self.archive.best(n)[1] < before[n] - 1e-9:            # record : on garde toute sa généalogie
                m = meta[b]
                self._stat(m["origin"], m["kind"], "records")
                self.lineage.append(dict(gen=self.gen, n=n, origin=m["origin"], kind=m["kind"],
                                         L_before=before[n], L_after=self.archive.best(n)[1],
                                         parent=m["parent"], parent_L=m["parent_L"], moved=m["moved"],
                                         start=items[b][1], start_L=items[b][2], result=self.archive.best(n)[0]))
        rec = [n for n in ns if self.archive.best(n)[1] < before[n] - 1e-9]
        self.history.append(dict(gen=self.gen, score=self.archive.score(self.all_ns), records=rec,
                                 time=time.time() - t0))
        if verbose:
            print(f"gén {self.gen:3d}  score={self.history[-1]['score']:.5f}  records={rec}  "
                  f"({self.history[-1]['time']:.0f}s)", flush=True)
        self.gen += 1

    def run(self, gens, verbose=True):
        """gens générations ; la part de graines neuves passe de seed_frac[0] à seed_frac[1] au fil du lancement."""
        a, b = self.seed_frac
        for i in range(gens):
            self.step(a + (b - a) * i / max(1, gens - 1), verbose)

    def polish(self, top=4, verbose=True):
        """Resserrage fin (petite marge) des meilleures élites : récupère les derniers 1e-5..1e-4."""
        ns = self._searchable(self.ns)
        items = [(n, e[0], e[1] + 1e-9) for n in ns for e in self.archive.el[n][:top]]
        if not items:
            return
        before = {n: self.archive.best(n) for n in ns}
        for (n, P, L) in squeeze_batch(items, **FINE):
            if math.isfinite(L):
                self.archive.offer(n, P, "polish")
        for n, (P0, L0, _) in before.items():
            if self.archive.best(n)[1] < L0 - 1e-9:
                self.lineage.append(dict(gen=self.gen, n=n, origin="polissage", kind="polissage", L_before=L0,
                                         L_after=self.archive.best(n)[1], parent=P0, parent_L=L0, moved=None,
                                         start=P0, start_L=L0, result=self.archive.best(n)[0]))
        if verbose:
            print("après polissage : score =", f"{self.archive.score(self.all_ns):.6f}")

    def table(self, ns=None):
        """Meilleur L par n ; connu = record publié (known.py), ecart < 0 = mieux que le record ;
        optimum = prouvé / conjecturé / contre-ex. (L réfute la conjecture) ; verrou = configuration figée."""
        rows = []
        for n in (self.all_ns if ns is None else ns):
            _, L, src = self.archive.best(n)
            K = known_L(n)
            rows.append(dict(n=n, L=round(L, 6), connu=None if K is None else round(K, 6),
                             ecart=None if K is None else round(L - K, 6), optimum=optimum_status(n, L),
                             verrou=n in self.archive.locked, score=round(L / math.sqrt(n) - 1, 6), source=src))
        return pd.DataFrame(rows)

    def write(self, path, skip_grid=False, fixed=None):
        """Écrit la meilleure configuration de chaque n (nombres en repr : relecture exacte au bit près).

        fixed : {n: P} écrites telles quelles (configurations verrouillées déjà présentes dans ce fichier), même
        avec skip_grid."""
        fixed = fixed or {}
        lines, rid = ["id,n,square_id,x,y,angle"], 0
        for n in self.all_ns:
            P, L, _ = self.archive.best(n)
            if n in fixed:
                P = fixed[n]
            elif skip_grid and L >= math.ceil(math.sqrt(n)) - 1e-12:
                continue
            for i, (x, y, a) in enumerate(P.tolist()):
                lines.append(f"{rid},{n},{i},{x!r},{y!r},{a!r}")
                rid += 1
        with open(path, "w", newline="\n") as f:
            f.write("\n".join(lines) + "\n")

    def differs_from(self, prev, fixed=()):
        """Vrai si l'archive contient une n absente de `prev` ({n: L}) ou strictement meilleure (hors n de `fixed`,
        réécrites à l'identique)."""
        if prev is None:
            return True
        return any(n not in fixed and (n not in prev or self.archive.best(n)[1] < prev[n] - 1e-12)
                   for n in self.all_ns)


def write_verified(s, path, skip_grid=False, fixed=None):
    """Écrit dans path.tmp, vérifie exactement, puis remplace path d'un coup (jamais de fichier à moitié écrit).

    Vérifie aussi que chaque n verrouillée est écrite au bit près comme sa configuration figée (fixed[n] si
    donnée, sinon celle de l'archive)."""
    tmp = path + ".tmp"
    s.write(tmp, skip_grid, fixed)
    ok, _ = verify_submission(tmp, verbose=False)
    if not ok:
        raise RuntimeError(f"vérification échouée, fichier laissé dans {tmp}")
    if s.archive.locked:
        cfg, _ = load_submission(tmp)
        fixed = fixed or {}
        for n in s.archive.locked:
            want = fixed[n] if n in fixed else s.archive.best(n)[0]
            if n in cfg and not np.array_equal(cfg[n], want):
                raise RuntimeError(f"n={n} est verrouillée mais sa configuration a changé ; fichier laissé dans {tmp}")
    os.replace(tmp, path)


def parse_ns(s):
    """"2-30", "5,10,28", "2-10,28", 28, [5, 28] ; "todo" -> tous les n documentés (run() garde ceux en retard)."""
    if isinstance(s, (int, np.integer)):
        return [int(s)]
    if isinstance(s, (list, tuple, range, set)):
        return sorted({int(n) for n in s})
    s = str(s).strip()
    if s == "todo":
        return todo_candidates()
    out = set()
    for part in s.split(","):
        part = part.strip()
        if part:
            a, _, b = part.partition("-")
            out.update(range(int(a), int(b or a) + 1))
    return sorted(out)


def current_best(paths=(BACKUP, SUBMISSION)):
    """n -> meilleur L valide parmi les fichiers existants."""
    best = {}
    for p in paths:
        if os.path.exists(p):
            cfg, _ = load_submission(p)
            for n, P in cfg.items():
                r = check_config(P, n=n)
                if r["valid"]:
                    best[n] = min(best.get(n, math.inf), r["L"])
    return best


def run(ns="2-30", gens=15, pop=128, out=SUBMISSION, init=(), seed=None, skip_grid=False, verbose=True,
        backup=BACKUP):
    """Lance la recherche, fusionne avec les solutions existantes, écrit `out` (vérifié) et la sauvegarde.

    ns     : n à chercher ("2-30", "5,10,28", [28]) ; "todo" = les n dont le meilleur L est au-dessus du record
             publié (known.py).
    gens   : générations (0 = seulement polir les solutions existantes).
    seed   : graine aléatoire (None = nouvelle à chaque appel, affichée pour pouvoir rejouer).
    init   : autres CSV dont les configurations servent d'élites de départ.
    Les n présentes dans la sauvegarde ou dans `out` sont toujours conservées dans les fichiers écrits.
    Les n qui ont atteint leur optimum (prouvé ou conjecturé, voir known.py) sont verrouillées : jamais cherchées
    ni polies, et la configuration de chaque fichier est réécrite au bit près.
    Retourne l'objet Search (s.table() pour le tableau des résultats)."""
    todo = isinstance(ns, str) and ns.strip() == "todo"
    req = [] if todo else parse_ns(ns)
    files = [p for p in dict.fromkeys([backup, out, *init]) if os.path.exists(p)]
    loaded, problems = {}, {}
    for p in files:
        loaded[p], problems[p] = load_submission(p)
    keep = set(req) | set(loaded.get(backup, {})) | set(loaded.get(out, {}))
    s = Search(sorted(keep), search=[], pop=pop, seed=seed)
    prev = {}                                            # {fichier: {n: L}} des configurations correctes
    for p in files:
        valid, improved, prev[p] = s.add(loaded[p], os.path.basename(p))
        for n in problems[p]:                            # square_id incorrects : le fichier sera réécrit
            prev[p].pop(n, None)
        if verbose:
            print(f"{_rel(p)} : {len(loaded[p])} configurations, {valid} valides, {improved} améliorent l'archive")
    # configurations optimales de chaque fichier : figées, réécrites telles quelles
    fixed = {p: {n: loaded[p][n] for n, L in prev[p].items() if is_solved(n, L)} for p in files}
    s.lock_solved([fixed[p] for p in dict.fromkeys([out, backup, *init]) if p in fixed])
    contre = [n for n in s.all_ns if is_counterexample(n, s.archive.best(n)[1])]
    if verbose:
        print(f"verrouillées (optimum prouvé ou conjecturé atteint) : {len(s.archive.locked)} n")
        if contre:
            print(f"contre-exemples à la conjecture C(a²−⌊a/2⌋) = … = C(a²) = a (non verrouillés) : {fmt_ranges(contre)}")

    if todo:                                            # n en retard sur le record publié (absents = grille)
        req = [n for n in todo_candidates()
               if is_behind(n, s.archive.best(n)[1] if n in s._all else math.ceil(math.sqrt(n)))]
        s.extend(req)
        if verbose:
            print(f"en retard sur le record publié : {fmt_ranges(req) or 'aucun'}")
    cand = [n for n in req if not is_perfect_square(n)]
    skipped = [n for n in cand if n in s.archive.locked]
    s.ns = s._searchable(cand)
    if verbose:
        print(f"score de départ ({len(s.all_ns)} n) : {s.archive.score(s.all_ns):.5f}")
        if skipped:
            print(f"optimum atteint, verrouillées et sautées : {fmt_ranges(skipped)}")
        print(f"recherche sur n = {fmt_ranges(s.ns) or 'aucun'}  (seed={s.seed})")

    interrupted = False
    try:
        if s.ns and gens > 0:
            s.run(gens, verbose)
    except KeyboardInterrupt:
        interrupted = True
        print("\ninterrompu : sauvegarde de ce qui a été trouvé (polissage sauté)")
    except BaseException:
        _save(s, out, backup, prev, fixed, skip_grid, verbose)  # on garde les records avant de propager l'erreur
        raise
    if s.ns and not interrupted:
        try:
            s.polish(verbose=verbose)
        except KeyboardInterrupt:
            print("\npolissage interrompu : sauvegarde")
    _save(s, out, backup, prev, fixed, skip_grid, verbose)
    if verbose and req:
        print(s.table([n for n in req if n in s._all]).to_string(index=False))
        print(f"score final ({len(s.all_ns)} n) : {s.archive.score(s.all_ns):.6f}")
    return s


def _save(s, out, backup, prev, fixed, skip_grid, verbose):
    """Écrit la sauvegarde puis la soumission, seulement si elles changent ; chaque fichier est vérifié.
    fixed : {fichier: {n: P}} configurations verrouillées de chaque fichier, réécrites au bit près."""
    for path, sg in dict.fromkeys([(backup, False), (out, skip_grid)]):
        fx = {n: P for n, P in fixed.get(path, {}).items() if n in s.archive.locked}
        if sg or s.differs_from(prev.get(path), fx):
            write_verified(s, path, sg, fx)
            if verbose:
                print(f"écrit et vérifié : {_rel(path)}")
        elif verbose:
            print(f"{_rel(path)} : inchangé")


def main():
    ap = argparse.ArgumentParser(prog="python -m sqpack", description="Recherche de packings Squares in Square")
    ap.add_argument("--ns", default="2-30", help='"2-30", "5,10,28" ou "todo" (n en retard sur le record publié)')
    ap.add_argument("--gens", type=int, default=15, help="générations (0 = polissage seul)")
    ap.add_argument("--pop", type=int, default=128)
    ap.add_argument("--init", nargs="*", default=[], help="autres CSV servant d'élites de départ")
    ap.add_argument("--out", default=SUBMISSION)
    ap.add_argument("--skip-grid", action="store_true", help="n'écrit pas les n restés sur la grille")
    ap.add_argument("--seed", type=int, default=None)
    a = ap.parse_args()
    run(a.ns, a.gens, a.pop, a.out, a.init, seed=a.seed, skip_grid=a.skip_grid)


if __name__ == "__main__":
    main()
