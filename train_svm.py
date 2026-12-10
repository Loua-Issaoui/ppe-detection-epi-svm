"""
Entrainement : un SVM par equipement qui repond a la question
    "l'equipement est-il PORTE dans cette zone du corps ?"   (1 = porte, 0 = absent)

Donnees : crops_zones/<split>/<equipement>/{pos,neg}/   (cree par prepare_zones.py)
Option  : extra_neg/<equipement>/*.jpg  = vos propres exemples "sans equipement"
          (ex: extra_neg/helmet/, extra_neg/safety_shoes/), ajoutes au train seulement.

Lancement : python train_svm.py                 (tous les equipements)
            python train_svm.py helmet gloves   (certains seulement)
"""
import sys
import time
from pathlib import Path

import cv2
import joblib
import numpy as np
from skimage.feature import hog, local_binary_pattern
from sklearn.metrics import (classification_report, confusion_matrix, f1_score,
                             roc_auc_score)
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

CROPS = Path("crops_zones")
EXTRA = Path("extra_neg")
CLASSES = ["glasses", "gloves", "helmet", "safety shoes", "vest"]
USE = ("hog", "color", "lbp")


# ---------------------------------------------------------------------------
# Features (utilisees aussi par detect_absence.py : ne pas changer sans re-entrainer)
# ---------------------------------------------------------------------------
def extract(img, use=USE):
    img = cv2.resize(img, (64, 64))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    f = []
    if "hog" in use:
        f.append(hog(gray, orientations=9, pixels_per_cell=(8, 8),
                     cells_per_block=(2, 2), block_norm="L2-Hys"))
    if "color" in use:
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        c = cv2.calcHist([hsv], [0, 1, 2], None, [8, 4, 4],
                         [0, 180, 0, 256, 0, 256]).flatten()
        f.append(c / (c.sum() + 1e-6))
    if "lbp" in use:
        l = local_binary_pattern(gray, 8, 1, "uniform")
        h, _ = np.histogram(l, bins=10, range=(0, 10), density=True)
        f.append(h)
    return np.hstack(f)


# ---------------------------------------------------------------------------
# Chargement
# ---------------------------------------------------------------------------
def load_full(split, cls, use=USE):
    """Renvoie X (features), y (1=porte, 0=absent) et src (origine de chaque image)."""
    X, y, src = [], [], []
    base = CROPS / split / cls
    for label, sub in [(1, "pos"), (0, "neg")]:
        for p in sorted((base / sub).glob("*.jpg")):
            img = cv2.imread(str(p))
            if img is not None:
                X.append(extract(img, use))
                y.append(label)
                src.append(p.stem.split("_")[0])     # pos / zone / autre / fond
    if split == "train":
        for p in sorted((EXTRA / cls.replace(" ", "_")).glob("*.jpg")):
            img = cv2.imread(str(p))
            if img is not None:
                X.append(extract(img, use))
                y.append(0)
                src.append("extra")
    return np.array(X), np.array(y), np.array(src)


def load(split, cls, use=USE):
    """Version simple (X, y), utilisee par compare_models.py."""
    X, y, _ = load_full(split, cls, use)
    return X, y


# ---------------------------------------------------------------------------
# Entrainement d'un equipement
# ---------------------------------------------------------------------------
def run(cls, use=USE, fast=True):
    Xtr, ytr, s_tr = load_full("train", cls, use)
    Xva, yva, _ = load_full("valid", cls, use)
    Xte, yte, s_te = load_full("test", cls, use)

    print(f"\n=== {cls} ===")
    print("Train :", {s: int((s_tr == s).sum()) for s in np.unique(s_tr)})
    n_zone = int((s_tr == "zone").sum() + (s_tr == "extra").sum())
    if n_zone < 300:
        print(f"ATTENTION : seulement {n_zone} exemples 'zone sans equipement' pour {cls}.")
        print("  Le modele risque de ne pas bien reconnaitre l'ABSENCE.")
        print(f"  Ajoutez des images de la zone sans equipement dans extra_neg/{cls.replace(' ', '_')}/")

    pipe = Pipeline([("sc", StandardScaler()),
                     ("svm", SVC(class_weight="balanced"))])
    grid = {"svm__kernel": ["linear", "rbf"],
            "svm__C": [1, 10] if fast else [0.1, 1, 10, 100],
            "svm__gamma": ["scale"] if fast else ["scale", 0.01, 0.001]}

    # on regle sur "valid" (pas de validation croisee : plus rapide)
    best, best_f1 = None, -1
    t = time.time()
    for params in ParameterGrid(grid):
        pipe.set_params(**params)
        pipe.fit(Xtr, ytr)
        f1 = f1_score(yva, pipe.predict(Xva))
        if f1 > best_f1:
            best_f1, best = f1, params
    pipe.set_params(**best)
    pipe.fit(Xtr, ytr)
    duree = time.time() - t

    print(f"reglages retenus : {best} | F1 valid : {best_f1:.3f} | duree {duree:.0f}s")
    print("Accuracy train :", round(float((pipe.predict(Xtr) == ytr).mean()), 3))

    pred = pipe.predict(Xte)
    print(classification_report(yte, pred, target_names=["absent", "porte"], digits=3))
    print("matrice de confusion [lignes=vrai, colonnes=predit] (absent, porte):\n",
          confusion_matrix(yte, pred))
    print("ROC-AUC:", round(roc_auc_score(yte, pipe.decision_function(Xte)), 3))

    # Les 3 chiffres qui comptent pour votre objectif (detecter l'ABSENCE)
    vrai_absent, vrai_porte = (yte == 0), (yte == 1)
    print("\n--- Lecture pour le projet ---")
    print(f"Equipement bien porte, declare ABSENT a tort (fausse alerte) : "
          f"{(pred[vrai_porte] == 0).mean():.1%}")
    print(f"Equipement absent, declare PORTE a tort (absence ratee)      : "
          f"{(pred[vrai_absent] == 1).mean():.1%}")
    zone = (s_te == "zone")
    if zone.any():
        print(f"Zones du corps SANS equipement reconnues absentes            : "
              f"{(pred[zone] == 0).mean():.1%}  ({int(zone.sum())} zones)")
    return pipe


if __name__ == "__main__":
    Path("models").mkdir(exist_ok=True)
    demandes = [a.replace("_", " ") for a in sys.argv[1:]] or CLASSES
    for cls in demandes:
        if cls not in CLASSES:
            print("Equipement inconnu :", cls)
            continue
        model = run(cls)
        joblib.dump(model, f"models/svm_{cls.replace(' ', '_')}.joblib")
    print("\nmodeles sauvegardes dans models/")
