"""Emplacements des fichiers du projet (indépendants du dossier courant)."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SUBMISSION = os.path.join(ROOT, "submission.csv")
BACKUP = os.path.join(ROOT, "sqpack", "best.csv")   # écrit uniquement par sqpack
