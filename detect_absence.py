"""
Detection de l'ABSENCE d'equipement de protection, zone par zone.

Principe (machine learning classique, sans deep learning) :
  1. Trouver la personne        -> detecteur HOG+SVM d'OpenCV
  2. Trouver le visage          -> cascade de Haar d'OpenCV (affine la tete et les yeux)
  3. Definir les zones du corps -> tete, yeux, torse, mains, pieds
  4. Dans CHAQUE zone, demander au SVM de l'equipement : "est-il present ici ?"
  5. Zone sans equipement       -> ABSENT (rouge). Une absence = employe NON CONFORME.

Utilisation :
    python detect_absence.py photo.jpg
    python detect_absence.py photo.jpg --buste     (photo de la taille / du buste)
    python detect_absence.py                       (toutes les images de images_test/)
"""
import sys
import time
from pathlib import Path

import cv2
import joblib
import numpy as np

from train_svm import extract, CLASSES

# ---------------------------------------------------------------------------
# PARAMETRES A REGLER
# ---------------------------------------------------------------------------
WORK_WIDTH = 640

# Equipements obligatoires (retirez ceux qui ne sont pas exiges)
REQUIS = ["helmet", "glasses", "vest", "gloves", "safety shoes"]

# Seuil du score SVM pour dire "present" dans une zone.
# Plus haut = plus strict (plus d'absences declarees). Plus bas = plus tolerant.
SEUIL = {"helmet": 0.5, "glasses": 0.5, "vest": 0.5,
         "gloves": 0.5, "safety shoes": 0.5}

# Pour les paires (gants, chaussures) : "all" = les deux doivent etre presents,
# "any" = un seul suffit.
REGLE_PAIRE = "all"

STRIDE_FRAC = 0.25       # pas de la fenetre = un quart de sa taille
UTILISER_VISAGE = True   # affiner tete et yeux avec la detection de visage

# Zones en fractions de la boite de la personne : (x_min, y_min, x_max, y_max)
# Profil "corps" : personne entiere, debout.
# Profil "buste" : photo en gros plan (tete + torse), comme votre exemple.
PROFILS = {
    "corps": {
        "tete":         (0.15, 0.00, 0.85, 0.30),   # zone ou chercher le visage
        "helmet":       [(0.20, 0.00, 0.80, 0.20)],
        "glasses":      [(0.30, 0.05, 0.70, 0.16)],
        "vest":         [(0.15, 0.17, 0.85, 0.58)],
        "gloves":       [(0.00, 0.38, 0.30, 0.62), (0.70, 0.38, 1.00, 0.62)],
        "safety shoes": [(0.05, 0.85, 0.50, 1.00), (0.50, 0.85, 0.95, 1.00)],
    },
    "buste": {
        "tete":         (0.15, 0.00, 0.85, 0.60),
        "helmet":       [(0.20, 0.00, 0.80, 0.40)],
        "glasses":      [(0.30, 0.12, 0.70, 0.35)],
        "vest":         [(0.10, 0.25, 0.90, 0.90)],
        "gloves":       [(0.00, 0.50, 0.30, 1.00), (0.70, 0.50, 1.00, 1.00)],
        "safety shoes": [],      # pieds non visibles : equipement ignore
    },
}

# Forme (largeur / hauteur) et tailles des fenetres, en fraction de la largeur de la zone
ASPECT = {"helmet": 1.0, "glasses": 2.0, "vest": 0.75, "gloves": 1.0, "safety shoes": 1.0}
SCALES = {"helmet": (0.6, 0.8, 1.0), "glasses": (0.5, 0.75, 1.0),
          "vest": (0.7, 0.85, 1.0), "gloves": (0.5, 0.75, 1.0),
          "safety shoes": (0.5, 0.75, 1.0)}

NOMS_FR = {"helmet": "casque", "glasses": "lunettes", "vest": "gilet",
           "gloves": "gants", "safety shoes": "chaussures"}

VERT, ROUGE, BLEU = (0, 200, 0), (0, 0, 255), (255, 120, 0)

# ---------------------------------------------------------------------------
# Chargement des modeles et des detecteurs OpenCV
# ---------------------------------------------------------------------------
models = {c: joblib.load(f"models/svm_{c.replace(' ', '_')}.joblib") for c in CLASSES}

hog_personne = cv2.HOGDescriptor()
hog_personne.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

cascade_visage = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


# ---------------------------------------------------------------------------
# Outils
# ---------------------------------------------------------------------------
def clip(box, W, H):
    x0, y0, x1, y1 = box
    return (max(int(x0), 0), max(int(y0), 0), min(int(x1), W), min(int(y1), H))


def frac_vers_pixels(personne, f):
    px, py, pw, ph = personne
    return (px + f[0] * pw, py + f[1] * ph, px + f[2] * pw, py + f[3] * ph)


def trouver_personnes(img):
    """Detecteur de personnes HOG+SVM (marche surtout sur des personnes entieres)."""
    rects, poids = hog_personne.detectMultiScale(
        img, winStride=(8, 8), padding=(8, 8), scale=1.05)
    if len(rects) == 0:
        return []
    boites = [[int(v) for v in r] for r in rects]
    scores = [float(p) for p in np.array(poids).flatten()]
    idx = cv2.dnn.NMSBoxes(boites, scores, 0.0, 0.4)
    return [tuple(boites[i]) for i in np.array(idx).flatten()]


def trouver_visage(img, zone_tete):
    """Cherche un visage dans la zone de la tete. Renvoie (x, y, w, h) ou None."""
    W, H = img.shape[1], img.shape[0]
    x0, y0, x1, y1 = clip(zone_tete, W, H)
    if x1 - x0 < 30 or y1 - y0 < 30:
        return None
    gris = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    visages = cascade_visage.detectMultiScale(gris, 1.1, 4, minSize=(20, 20))
    if len(visages) == 0:
        return None
    fx, fy, fw, fh = max(visages, key=lambda v: v[2] * v[3])
    return (x0 + fx, y0 + fy, fw, fh)


def score_zone(img, cls, box):
    """Meilleur score SVM de l'equipement `cls` dans la zone `box`."""
    x0, y0, x1, y1 = box
    zw, zh = x1 - x0, y1 - y0
    if zw < 16 or zh < 16:
        return None, None
    fenetres, boites = [], []
    for s in SCALES[cls]:
        ww = int(zw * s)
        wh = int(ww / ASPECT[cls])
        if wh > zh:
            wh = zh
            ww = int(wh * ASPECT[cls])
        if ww < 16 or wh < 16:
            continue
        sx = max(int(ww * STRIDE_FRAC), 4)
        sy = max(int(wh * STRIDE_FRAC), 4)
        for y in range(y0, y1 - wh + 1, sy):
            for x in range(x0, x1 - ww + 1, sx):
                fenetres.append(extract(img[y:y + wh, x:x + ww]))
                boites.append((x, y, ww, wh))
    if not fenetres:
        return None, None
    scores = models[cls].decision_function(np.array(fenetres))
    i = int(np.argmax(scores))
    return float(scores[i]), boites[i]


def zones_de_la_personne(img, personne, profil):
    """Renvoie {equipement: [zone, ...]} en pixels, affine par le visage si trouve."""
    H, W = img.shape[:2]
    p = PROFILS[profil]
    zones = {c: [clip(frac_vers_pixels(personne, f), W, H) for f in p[c]]
             for c in CLASSES}

    if UTILISER_VISAGE:
        zone_tete = frac_vers_pixels(personne, p["tete"])
        v = trouver_visage(img, zone_tete)
        if v is not None:
            fx, fy, fw, fh = v
            zones["helmet"] = [clip((fx - 0.25 * fw, fy - 0.9 * fh,
                                     fx + 1.25 * fw, fy + 0.35 * fh), W, H)]
            zones["glasses"] = [clip((fx, fy + 0.15 * fh,
                                      fx + fw, fy + 0.60 * fh), W, H)]
    return zones


# ---------------------------------------------------------------------------
# Analyse d'une personne
# ---------------------------------------------------------------------------
def analyser(img, personne, profil):
    zones = zones_de_la_personne(img, personne, profil)
    resultats = {}      # cls -> liste de (zone, score, present)
    for cls in CLASSES:
        if cls not in REQUIS or not zones[cls]:
            continue
        liste = []
        for z in zones[cls]:
            sc, _ = score_zone(img, cls, z)
            if sc is None:
                continue
            liste.append((z, sc, sc > SEUIL[cls]))
        if liste:
            resultats[cls] = liste

    statut = {}         # cls -> True (present) / False (absent)
    for cls, liste in resultats.items():
        flags = [p for _, _, p in liste]
        statut[cls] = all(flags) if REGLE_PAIRE == "all" else any(flags)
    return resultats, statut


def dessiner(img, personne, profil, resultats, statut):
    px, py, pw, ph = personne
    cv2.rectangle(img, (px, py), (px + pw, py + ph), BLEU, 1)

    for cls, liste in resultats.items():
        for (x0, y0, x1, y1), sc, present in liste:
            couleur = VERT if present else ROUGE
            cv2.rectangle(img, (x0, y0), (x1, y1), couleur, 2)
            txt = f"{NOMS_FR[cls]}: {'OK' if present else 'ABSENT'} ({sc:.1f})"
            cv2.putText(img, txt, (x0 + 2, max(y0 + 12, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, couleur, 1)

    manquants = [NOMS_FR[c] for c, ok in statut.items() if not ok]
    if manquants:
        verdict, couleur = "NON CONFORME - sans " + ", ".join(manquants), ROUGE
    else:
        verdict, couleur = "CONFORME", VERT
    y_txt = py - 8 if py > 24 else py + ph - 8
    cv2.putText(img, verdict, (max(px, 2), y_txt),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, couleur, 2)
    return verdict


def traiter_image(img, forcer_buste=False):
    h0, w0 = img.shape[:2]
    img = cv2.resize(img, (WORK_WIDTH, int(h0 * WORK_WIDTH / w0)))
    H, W = img.shape[:2]

    if forcer_buste:
        personnes, profil = [(0, 0, W, H)], "buste"
    else:
        personnes = trouver_personnes(img)
        profil = "corps"
        if not personnes:                       # photo en gros plan : on prend toute l'image
            personnes, profil = [(0, 0, W, H)], "buste"
            print("   Aucune personne entiere trouvee -> mode 'buste' sur toute l'image")

    verdicts = []
    for pers in personnes:
        resultats, statut = analyser(img, pers, profil)
        verdict = dessiner(img, pers, profil, resultats, statut)
        verdicts.append(verdict)
        for cls, liste in resultats.items():
            for _, sc, present in liste:
                print(f"   {NOMS_FR[cls]:11s} score={sc:5.2f} -> "
                      f"{'present' if present else 'ABSENT'}")
        print("  ", verdict)
    return img, verdicts


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    forcer_buste = "--buste" in sys.argv

    Path("results").mkdir(exist_ok=True)
    if args:
        chemins = [Path(a) for a in args]
    else:
        d = Path("images_test")
        chemins = sorted(list(d.glob("*.jpg")) + list(d.glob("*.jpeg")) + list(d.glob("*.png")))
    if not chemins:
        print("Aucune image trouvee. Mettez des images dans 'images_test/'.")

    for p in chemins:
        img = cv2.imread(str(p))
        if img is None:
            print("Impossible de lire :", p)
            continue
        print(p.name)
        t0 = time.time()
        sortie, _ = traiter_image(img, forcer_buste)
        cv2.imwrite(f"results/{p.stem}_absence.jpg", sortie)
        print(f"   ({time.time() - t0:.1f} s)")

    print("Termine, voir le dossier results/")
