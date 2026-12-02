"""Squares in Square : géométrie exacte, vérification, resserrage GPU et recherche évolutive.

    from sqpack import run, verify, show_file
    s = run("2-30", gens=15)      # cherche, fusionne, vérifie, écrit submission.csv
    s = run("2-30", gens=0)       # polit seulement les solutions existantes
    verify()                      # re-vérifie submission.csv
    show_file(ns=[5, 10, 28])     # affiche des solutions
    show_mutations(28)            # effet de chaque type de mutation sur la meilleure config de n=28
    show_lineage(s)               # d'où viennent les records de la recherche s
    s.mutation_stats()            # efficacité de chaque type de mutation / de graine
"""
from .paths import SUBMISSION, BACKUP
from .search import run, current_best, Search
from .plot import show, show_file, show_mutations, show_lineage
from .verify import verify_submission, check_config
from .known import known_L, is_proven, is_conjectured, is_optimal
from .seeds import MUTATIONS, mutate


def verify(path=SUBMISSION, verbose=True):
    """Vérifie exactement un CSV de soumission ; renvoie True s'il est entièrement valide."""
    ok, _ = verify_submission(path, verbose=verbose)
    return ok
