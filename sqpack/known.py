"""Meilleurs côtés L publiés pour n carrés unitaires, n dont l'optimalité est prouvée ou conjecturée.

Source : page « Squares in Squares » d'Erich Friedman, tenue depuis par David Ellsworth
(https://kingbird.myphotos.cc/packing/squares_in_squares.html), relevée le 2026-12-02.
Valeurs tronquées à 14 décimales comme sur la page. Pour n <= 324 absent de KNOWN_L, la grille ⌈√n⌉ est
le meilleur empilement publié ; au-delà, seuls quelques n sont documentés (known_L renvoie None sinon, sauf
pour les n optimaux ci-dessous, où il renvoie la grille).

Ces records ne sont pas des optimums : ils peuvent être battus (ecart < 0 dans run().table()).
Optimaux (is_optimal) : une fois leur optimum atteint, run() ne les cherche plus et verrouille leur configuration.
  * prouvés (is_proven) : PROVEN, les carrés parfaits, et a²−1, a²−2 pour tout a (Nagamochi 2005) ;
  * conjecturés (is_conjectured) : C(a²) = C(a²−1) = … = C(a²−⌊a/2⌋) = a, c'est-à-dire la grille optimale pour
    a²−⌊a/2⌋ <= n <= a². Aucune donnée connue ne la contredit (records publiés et best.csv, relevé du 2026-12-02 :
    pour chaque a, le plus petit k avec C(a²−k) < a connu vaut ~0,7a+2,5, soit 10 pour a=10 et 25 pour a=32).
    La version plus forte jusqu'à a²−a est fausse : n = 90, 110, 132, 156, … tiennent dans un côté < a.
    USE_CONJECTURE = False désactive la conjecture ; une n de la plage réfutée par un record publié en est exclue
    (CONJECTURE_REFUTED, vide aujourd'hui).
"""
import math

SOURCE = "https://kingbird.myphotos.cc/packing/squares_in_squares.html"
TRIVIAL_UP_TO = 324

KNOWN_L = {
    5: 2.70710678118654, 10: 3.70710678118654, 11: 3.87708359002281, 17: 4.67553009360455,
    18: 4.82287565553229, 19: 4.88561808316412, 26: 5.62132034355964, 27: 5.70710678118654,
    28: 5.82444461667405, 29: 5.93383346267692, 37: 6.59861960924436, 38: 6.70710678118654,
    39: 6.81072208306864, 40: 6.82842712474619, 41: 6.92669309446880, 50: 7.57142857142857,
    51: 7.70079923541701, 52: 7.70710678118654, 53: 7.82287565553229, 54: 7.84666719284348,
    55: 7.94577100750391, 65: 8.53553390593273, 66: 8.65685424949238, 67: 8.70710678118654,
    68: 8.7987961402601, 69: 8.82719465572973, 70: 8.88166675700900, 71: 8.94407155757031,
    82: 9.53553390593273, 83: 9.63475764863108, 84: 9.70710678118654, 85: 9.74264068711928,
    86: 9.82287565553229, 87: 9.83881526994826, 88: 9.88815305375857, 89: 9.94974746830583,
    101: 10.53553390593273, 102: 10.61138794077522, 103: 10.70378195534367, 104: 10.70710678118654,
    105: 10.80761933330707, 106: 10.82297973416944, 107: 10.84666719284348, 108: 10.92591939016138,
    109: 10.94974746830583, 110: 10.99679327401957, 122: 11.53553390593273, 123: 11.60139979378801,
    124: 11.65685424949238, 125: 11.70710678118654, 126: 11.77473513240654, 127: 11.82287565553229,
    128: 11.82509196821368, 129: 11.88130621809000, 130: 11.91119052015898, 131: 11.95652543280926,
    132: 11.99137344423646, 145: 12.53553390593273, 146: 12.60090777851301, 147: 12.65685424949238,
    148: 12.65685424949238, 149: 12.70710678118654, 150: 12.77817459305202, 151: 12.82287565553229,
    152: 12.83095954472600, 153: 12.88166675700900, 154: 12.93166712962655, 155: 12.95844711161529,
    156: 12.98208376048414, 170: 13.53553390593273, 171: 13.57142857142857, 172: 13.61898898660160,
    173: 13.65685424949238, 174: 13.70710678118654, 175: 13.77817459305202, 176: 13.82287565553229,
    177: 13.82302875075647, 178: 13.84666719284348, 179: 13.89534106997649, 180: 13.93508705291129,
    181: 13.95690672341755, 182: 13.97419105332569, 197: 14.53553390593273, 198: 14.57142857142857,
    199: 14.61898898660160, 200: 14.65685424949238, 201: 14.70710678118654, 202: 14.72792206135785,
    203: 14.77817459305202, 204: 14.82287565553229, 205: 14.82445114612408, 206: 14.87221902560728,
    207: 14.89395494255333, 208: 14.93776656277905, 209: 14.95861500087481, 210: 14.97413341886404,
    226: 15.53553390593273, 227: 15.57106781186547, 228: 15.60902282132495, 229: 15.65685424949238,
    230: 15.68292682926829, 231: 15.70710678118654, 232: 15.77817459305202, 233: 15.77817459305202,
    234: 15.82287565553229, 235: 15.82660563342856, 236: 15.87607539315201, 237: 15.91421356237309,
    238: 15.93965520031394, 239: 15.95635358406308, 240: 15.97556282833087, 241: 15.99080517810520,
    257: 16.53553390593273, 258: 16.57106781186547, 259: 16.60257141234448, 260: 16.65685424949238,
    261: 16.68292682926829, 262: 16.70710678118654, 263: 16.74264068711928, 264: 16.77817459305202,
    265: 16.77817459305202, 266: 16.82306208283780, 267: 16.84666719284348, 268: 16.87931143465371,
    269: 16.90596764828402, 270: 16.94062059800744, 271: 16.95499909412532, 272: 16.96971602419903,
    273: 16.98820725030513, 290: 17.53553390593273, 291: 17.53553390593273, 292: 17.60257141234448,
    293: 17.63414634146341, 294: 17.65685424949238, 295: 17.70710678118654, 296: 17.70710678118654,
    297: 17.74106074604732, 298: 17.77817459305202, 299: 17.82287565553229, 300: 17.82412338847854,
    301: 17.86889155557430, 302: 17.88674602860566, 303: 17.93125509556197, 304: 17.94910783564662,
    305: 17.96066201401205, 306: 17.96913960675661, 307: 17.98272201579610, 626: 25.52081528017130,
    1453: 38.62799971540531, 1765: 42.48797851186022, 1850: 43.48797851186022, 2043: 45.69642783940993,
}

# Optimalité prouvée (Göbel, Stromquist, Kearney-Shiu, Friedman, Nagamochi, Bentz), hors carrés parfaits.
PROVEN = frozenset({
    2, 3, 5, 6, 7, 8, 10, 13, 14, 15, 22, 23, 24, 33, 34, 35, 46, 47, 48, 62, 63, 79, 80, 98, 99, 119, 120,
    142, 143, 167, 168, 194, 195, 223, 224, 254, 255, 287, 288, 322, 323,
})


USE_CONJECTURE = True    # False : les n de la conjecture ne sont plus considérés comme optimaux


def _is_square(n):
    return math.isqrt(n) ** 2 == n


def ceil_sqrt(n):
    """⌈√n⌉ exact (côté de la grille)."""
    return math.isqrt(n - 1) + 1 if n > 0 else 0


def in_conjecture_range(n):
    """Vrai si a²−⌊a/2⌋ <= n <= a² avec a = ⌈√n⌉."""
    a = ceil_sqrt(n)
    return n >= 2 and a * a - a // 2 <= n


# n de la plage de la conjecture pour lesquels un empilement de côté < a est publié : la conjecture y est fausse.
CONJECTURE_REFUTED = frozenset(n for n, L in KNOWN_L.items() if in_conjecture_range(n) and L < ceil_sqrt(n) - 1e-9)


def is_proven(n):
    """Vrai si le meilleur côté connu pour n est prouvé optimal."""
    return _is_square(n) or n in PROVEN or (n >= 2 and (_is_square(n + 1) or _is_square(n + 2)))


def is_conjectured(n):
    """Vrai si la conjecture C(a²−⌊a/2⌋) = … = C(a²) = a donne la grille comme optimale pour n (sans preuve) et
    qu'aucun record publié ne la contredit. Un empilement de côté < a trouvé pour n la réfuterait."""
    return USE_CONJECTURE and in_conjecture_range(n) and not is_proven(n) and n not in CONJECTURE_REFUTED


def is_optimal(n):
    """Vrai si l'optimum de n est connu : prouvé, ou supposé par la conjecture."""
    return is_proven(n) or is_conjectured(n)


def known_L(n):
    """Meilleur côté publié pour n (la grille pour les n optimaux non listés), ou None si n n'est pas documenté."""
    if n in KNOWN_L:
        return KNOWN_L[n]
    if _is_square(n) or n <= TRIVIAL_UP_TO or is_optimal(n):
        return float(ceil_sqrt(n))
    return None
