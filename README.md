# Squares in Square

Placer n carrés unitaires sans chevauchement dans le plus petit carré possible (côté L) ; score `L/√n − 1`.

## Utilisation

Ouvrir **`main.ipynb`**, ou bien :

```python
import sqpack
sqpack.run("2-30", gens=15)          # cherche, fusionne, vérifie, écrit submission.csv
sqpack.run([28], gens=20, pop=512)   # s'acharner sur un n
sqpack.run("2-30", gens=0)           # polir seulement les solutions existantes
sqpack.run("todo", gens=15)          # seulement les n en retard sur le record publié
sqpack.verify()                      # re-vérifie submission.csv
sqpack.show_file(ns=[5, 10, 28])     # affiche des solutions
```

### Voir les mutations

```python
sqpack.show_mutations(28)            # chaque type de mutation appliqué à la meilleure config de n=28, puis resserré
s = sqpack.run([17, 18], gens=5)
sqpack.show_lineage(s)               # d'où viennent les records : élite de départ -> mutation -> résultat
s.mutation_stats()                   # essais / légalisés / élites / records par type de mutation et de graine
```

Orange : carrés modifiés par la mutation ; pointillés : leur place avant ; rouge : chevauchements à résoudre.
Les types de mutation (`sqpack.MUTATIONS`) : `bruit` (tous les carrés un peu), `amas` (rotation d'un groupe de
carrés voisins), `orientation` (1 à 3 carrés changent d'angle), `deplacement` (un carré reposé ailleurs).

En ligne de commande, depuis ce dossier : `python -m sqpack --ns 2-30 --gens 20` (`--help` pour les options).

* `known.py` contient les records publiés (page « Squares in Squares » de Friedman tenue par D. Ellsworth,
  relevée le 2026-12-02) et les n dont l'optimum est connu (`sqpack.is_optimal`) :
  * **prouvés** : la liste de la page, les carrés parfaits, et a²−1, a²−2 pour tout a (Nagamochi 2005) ;
  * **conjecturés** : C(a²) = C(a²−1) = … = C(a²−⌊a/2⌋) = a, la grille serait optimale pour
    a²−⌊a/2⌋ ≤ n ≤ a². Aucune donnée connue ne la contredit : pour chaque a, le plus petit k tel qu'on sache
    placer a²−k carrés dans un côté < a vaut environ 0,7a+2,5 (10 pour a=10, 25 pour a=32). La version
    jusqu'à a²−a est fausse : n = 90, 110, 132, 156, … tiennent dans un côté < a. Si une n de la plage
    passait sous a, elle ne serait pas verrouillée (`optimum` = `contre-ex.` dans `s.table()`).
    `known.USE_CONJECTURE = False` désactive la conjecture.

  Une n qui a atteint son optimum est **verrouillée** : ni cherchée, ni polie, et sa configuration est réécrite
  au bit près dans `submission.csv` et `best.csv` (vérifié avant de remplacer le fichier). Un record publié non
  prouvé, lui, peut être battu (`ecart` < 0 dans `s.table()`).
* `seed=None` (défaut) : chaque lancement explore de nouvelles graines ; la graine est affichée pour pouvoir
  rejouer un lancement à l'identique.
* **Ctrl-C** pendant la recherche n'efface rien : les records trouvés sont vérifiés puis sauvegardés
  (le polissage est alors sauté ; `gens=0` le refait).

**Sécurité :** `run()` repart toujours de la sauvegarde `sqpack/best.csv` (écrite uniquement par sqpack) et du
fichier de sortie. Une relance ne peut donc jamais dégrader la soumission. Chaque fichier est écrit à côté,
vérifié exactement, puis remplacé d'un coup (jamais de fichier à moitié écrit), et seulement s'il change.
Seul `submission.csv` est la soumission ; ne pas le faire écrire par d'autres scripts.

## Organisation

```
main.ipynb        notebook principal
submission.csv    soumission Kaggle (id,n,square_id,x,y,angle ; angle en radians)
sqpack/
  search.py       boucle de recherche + run()
  seeds.py        graines structurées (bande diagonale à 45°, blocs tournés) et mutations
  squeeze.py      resserrage GPU float64 (listes de voisins) : rétrécit la boîte, n'accepte que des états légaux
  verify.py       vérification exacte (SAT) d'une configuration ou d'un CSV
  geometry.py     géométrie des carrés orientés, score
  known.py        meilleurs L connus (pour mesurer l'écart restant)
  plot.py         visualisation
  paths.py        emplacements des fichiers
  best.csv        sauvegarde automatique des meilleures solutions
tests/            tests (python -m pytest tests -q)
```

## Comment ça marche

1. **Graines** (`seeds.py`) : les meilleurs empilements connus ont presque tous des carrés droits en escalier
   dans deux coins opposés et une bande de carrés tournés le long de la diagonale. Les graines reproduisent
   cette structure avec des paramètres aléatoires. La moitié des côtés de boîte sont tirés près du meilleur L
   actuel (là où se trouvent les structures qui peuvent le battre), l'autre moitié dans un intervalle large.
2. **Mutations** : bruit, rotation d'un amas, réorientation, déplacement d'un carré, appliqués aux élites.
3. **Resserrage** (`squeeze.py`) : Adam sur (x, y, θ) pour annuler les chevauchements, puis la boîte est réduite
   tant que la configuration reste exactement légale. Tout le batch tourne en un seul appel GPU.
   * Tout est en **float64**, et une étape n'est acceptée que si la configuration est exactement légale en
     float64. Le float32 (option `dtype`) n'apporte rien : avec les listes de voisins, le temps est dominé par le
     lancement des noyaux GPU, et il donne des L un peu moins bons pour les grands n.
   * **Listes de voisins** : deux carrés dont les centres sont à plus de √2 ne peuvent pas se chevaucher. Seules
     les paires à moins de √2 + 0,5 sont calculées, et la liste est reconstruite dès qu'un carré a bougé de
     plus de 0,25. Le coût par pas est en O(n) au lieu de n(n−1)/2 paires.
4. **Archive** : les k meilleures configurations distinctes par n, toutes vérifiées en float64.

La vérification (`verify.py`) ne teste que les paires de centres à moins de √2 (les autres ne peuvent pas se
chevaucher), avec un arbre k-d : vérifier 1000 valeurs de n prend moins d'une seconde.

## Pourquoi plus de RL

Dans les anciennes expériences (Transformer, REINFORCE, PPO), les améliorations venaient du polissage et des
mutations, jamais de la politique, qui réapprenait la grille ou ses élites. Pour n = 28, l'ancien notebook
reste bloqué sur la grille 6×6 : sa politique est ancrée sur les cases de la grille et ses perturbations sont
trop faibles pour atteindre une structure en bande diagonale. Les graines structurées partent directement de
cette structure.
