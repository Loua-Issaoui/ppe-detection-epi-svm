"""
Construit le dataset "equipement porte / zone SANS equipement" a partir du dataset YOLO.

  pos          : l'equipement porte (decoupe de la boite annotee)
  neg zone     : la ZONE DU CORPS ou l'equipement devrait etre mais est absent
  neg autre    : decoupes d'AUTRES equipements (un gant n'est pas un casque)
  neg fond     : morceaux de fond sans aucune boite
  neg jambe    : (chaussures) bas de pantalon / cheville / sol a cote d'un pied

Resultat : crops_zones/<split>/<equipement>/{pos,neg}/

Lancement : python prepare_zones.py              (tous les equipements)
            python prepare_zones.py chaussures   (SEULEMENT les negatifs des chaussures)
"""
import random
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path("dataset")
OUT = Path("crops_zones")
NAMES = ['face shield', 'glasses', 'gloves', 'helmet', 'safety shoes', 'vest']   # ordre de data.yaml
EQUIP = ["glasses", "gloves", "helmet", "safety shoes", "vest"]

CAP = {"train": 2000, "valid": 500, "test": 500}
FRAC_AUTRES = {"default": 0.25, "safety shoes": 0.5}   # part max de negatifs "autres equipements"
PROBA_AUTRE = {"default": 0.3, "safety shoes": 0.6}
FRAC_FOND = 0.25
FRAC_JAMBE = 0.5          # chaussures : part de negatifs "jambe" (par rapport a CAP)
MARGE = 0.10
MIN_SIZE = 16
MAX_IMAGES_CALIB = 8000
BAS_IMAGE = 0.65          # chaussures : la zone doit etre sous cette fraction de la hauteur

MED = {"glasses": (0.062, 0.031), "gloves": (0.045, 0.055), "helmet": (0.058, 0.053),
       "safety shoes": (0.058, 0.055), "vest": (0.138, 0.227)}

random.seed(42)


# ---------------------------------------------------------------------------
# Outils
# ---------------------------------------------------------------------------
def images_du_dossier(d):
    return [p for p in d.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")]


def lire_boites(lbl, W, H):
    b = {c: [] for c in EQUIP}
    if not lbl.exists():
        return b
    for ligne in lbl.read_text().splitlines():
        p = ligne.split()
        if len(p) < 5:
            continue
        i = int(p[0])
        if i >= len(NAMES) or NAMES[i] not in b:
            continue
        xc, yc, w, h = (float(v) for v in p[1:5])
        b[NAMES[i]].append(((xc - w / 2) * W, (yc - h / 2) * H,
                            (xc + w / 2) * W, (yc + h / 2) * H))
    return b


def centre(b):
    return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)


def taille(b):
    return (b[2] - b[0], b[3] - b[1])


def elargir(b, m):
    w, h = taille(b)
    return (b[0] - m * w, b[1] - m * h, b[2] + m * w, b[3] + m * h)


def equipe_pres(boites, zone):
    zcx, zcy = centre(zone)
    zw, zh = taille(zone)
    for e in boites:
        ex, ey = centre(e)
        if abs(ex - zcx) < zw and abs(ey - zcy) < zh:
            return True
    return False


def chevauche(a, b):
    return a[0] < b[2] and a[2] > b[0] and a[1] < b[3] and a[3] > b[1]


def dans_image(z, W, H):
    return z[0] >= 0 and z[1] >= 0 and z[2] <= W and z[3] <= H


# ---------------------------------------------------------------------------
# Etape 1 : calibrer ou se trouve chaque equipement par rapport au gilet
# ---------------------------------------------------------------------------
FENETRES = {
    "helmet":       lambda dx, dy: abs(dx) < 0.5 and -1.6 < dy < -0.3,
    "glasses":      lambda dx, dy: abs(dx) < 0.5 and -1.6 < dy < -0.3,
    "gloves":       lambda dx, dy: 0.3 < abs(dx) < 1.2 and -0.2 < dy < 1.6,
    "safety shoes": lambda dx, dy: abs(dx) < 0.8 and 1.5 < dy < 4.0,     # CHANGE : plus bas
}


def calibrer(cibles):
    rel = {c: [] for c in FENETRES if c in cibles}
    if not rel:
        return {}
    d = ROOT / "train"
    for p in images_du_dossier(d / "images")[:MAX_IMAGES_CALIB]:
        W, H = Image.open(p).size
        b = lire_boites(d / "labels" / (p.stem + ".txt"), W, H)
        for v in b["vest"]:
            vcx, vcy = centre(v)
            vw, vh = taille(v)
            if vw < 20 or vh < 20:
                continue
            for c in rel:
                for e in b[c]:
                    ex, ey = centre(e)
                    ew, eh = taille(e)
                    dx, dy = (ex - vcx) / vw, (ey - vcy) / vh
                    if FENETRES[c](dx, dy):
                        rel[c].append((dx, dy, ew / vw, eh / vh))
    params = {}
    for c, vals in rel.items():
        if len(vals) < 30:
            print(f"ATTENTION : pas assez d'exemples pour calibrer '{c}' ({len(vals)})")
            continue
        a = np.array(vals)
        if c == "gloves":
            a[:, 0] = np.abs(a[:, 0])
        params[c] = tuple(float(x) for x in np.median(a, axis=0))
        print(f"calibration {c:13s}: dx={params[c][0]:+.2f} dy={params[c][1]:+.2f} "
              f"largeur={params[c][2]:.2f} hauteur={params[c][3]:.2f}  ({len(vals)} exemples)")
    return params


def calibrer_gilet():
    vals = []
    d = ROOT / "train"
    for p in images_du_dossier(d / "images")[:MAX_IMAGES_CALIB]:
        W, H = Image.open(p).size
        b = lire_boites(d / "labels" / (p.stem + ".txt"), W, H)
        for h in b["helmet"]:
            hcx, hcy = centre(h)
            hw, hh = taille(h)
            if hw < 8 or hh < 8:
                continue
            for v in b["vest"]:
                vcx, vcy = centre(v)
                vw, vh = taille(v)
                dx, dy = (vcx - hcx) / hw, (vcy - hcy) / hh
                if abs(dx) < 1.0 and 1.5 < dy < 8.0:
                    vals.append((dx, dy, vw / hw, vh / hh))
    if len(vals) < 30:
        print(f"ATTENTION : pas assez d'exemples pour calibrer le gilet ({len(vals)})")
        return None
    m = tuple(float(x) for x in np.median(np.array(vals), axis=0))
    print(f"calibration gilet/casque : dx={m[0]:+.2f} dy={m[1]:+.2f} "
          f"largeur={m[2]:.2f} hauteur={m[3]:.2f}  ({len(vals)} exemples)")
    return m


# ---------------------------------------------------------------------------
# Etape 2 : fabriquer les decoupes
# ---------------------------------------------------------------------------
SOURCES = ("pos", "zone", "autre", "fond", "jambe")


def sauver(img, box, split, c, source, cnt):
    H, W = img.shape[:2]
    x1, y1 = max(int(box[0]), 0), max(int(box[1]), 0)
    x2, y2 = min(int(box[2]), W), min(int(box[3]), H)
    if x2 - x1 < MIN_SIZE or y2 - y1 < MIN_SIZE:
        return
    sub = "pos" if source == "pos" else "neg"
    cv2.imwrite(str(OUT / split / c / sub / f"{source}_{cnt[(c, source)]}.jpg"),
                img[y1:y2, x1:x2])
    cnt[(c, source)] += 1


def traiter_split(split, params, params_gilet, cibles, neg_only):
    img_dir, lbl_dir = ROOT / split / "images", ROOT / split / "labels"
    for c in cibles:
        for sub in ("pos", "neg"):
            (OUT / split / c / sub).mkdir(parents=True, exist_ok=True)

    cnt = {(c, s): 0 for c in EQUIP for s in SOURCES}
    cap = CAP[split]
    q = {"pos": cap, "zone": cap, "fond": int(FRAC_FOND * cap), "jambe": int(FRAC_JAMBE * cap)}

    def quota_autre(c):
        return int(FRAC_AUTRES.get(c, FRAC_AUTRES["default"]) * cap)

    fichiers = images_du_dossier(img_dir)
    random.shuffle(fichiers)

    for p in fichiers:
        img = cv2.imread(str(p))
        if img is None:
            continue
        H, W = img.shape[:2]
        b = lire_boites(lbl_dir / (p.stem + ".txt"), W, H)
        toutes = [e for c in EQUIP for e in b[c]]

        # 1. positifs
        if not neg_only:
            for c in cibles:
                for e in b[c]:
                    if cnt[(c, "pos")] < q["pos"]:
                        sauver(img, elargir(e, MARGE), split, c, "pos", cnt)

        # 2. negatifs de zone (position deduite a partir du gilet)
        for v in b["vest"]:
            vcx, vcy = centre(v)
            vw, vh = taille(v)
            if vw < 20 or vh < 20:
                continue
            for c, (dx, dy, rw, rh) in params.items():
                if c not in cibles or cnt[(c, "zone")] >= q["zone"]:
                    continue
                for d in ([dx, -dx] if c == "gloves" else [dx]):
                    cx, cy = vcx + d * vw, vcy + dy * vh
                    zw, zh = rw * vw, rh * vh
                    zone = (cx - zw / 2, cy - zh / 2, cx + zw / 2, cy + zh / 2)
                    if not dans_image(zone, W, H):
                        continue
                    if equipe_pres(b[c], zone):
                        continue
                    if c == "safety shoes":
                        # CHANGE : tiers inferieur de l'image, et aucune chaussure dans la zone
                        if zone[1] < BAS_IMAGE * H:
                            continue
                        if any(chevauche(zone, e) for e in b["safety shoes"]):
                            continue
                    if cnt[(c, "zone")] < q["zone"]:
                        sauver(img, elargir(zone, MARGE), split, c, "zone", cnt)

        # 2b. negatifs de zone pour le GILET (torse sous un casque, sans gilet)
        if "vest" in cibles and params_gilet is not None and cnt[("vest", "zone")] < q["zone"]:
            gdx, gdy, grw, grh = params_gilet
            for hb in b["helmet"]:
                hcx, hcy = centre(hb)
                hw, hh = taille(hb)
                if hw < 8 or hh < 8:
                    continue
                cx, cy = hcx + gdx * hw, hcy + gdy * hh
                zw, zh = grw * hw, grh * hh
                zone = (cx - zw / 2, cy - zh / 2, cx + zw / 2, cy + zh / 2)
                if not dans_image(zone, W, H) or equipe_pres(b["vest"], zone):
                    continue
                if cnt[("vest", "zone")] < q["zone"]:
                    sauver(img, elargir(zone, MARGE), split, "vest", "zone", cnt)

        # 2c. NOUVEAU - chaussures : bas de pantalon / cheville / sol a cote d'un pied
        if "safety shoes" in cibles and cnt[("safety shoes", "jambe")] < q["jambe"]:
            for e in b["safety shoes"]:
                ew, eh = taille(e)
                if ew < 10 or eh < 10:
                    continue
                dx, dy = random.choice([(0, -1.3), (0, -1.8), (-1.6, 0), (1.6, 0), (0, 1.3)])
                z = (e[0] + dx * ew, e[1] + dy * eh, e[2] + dx * ew, e[3] + dy * eh)
                if not dans_image(z, W, H):
                    continue
                if any(chevauche(z, s) for s in b["safety shoes"]):
                    continue
                if cnt[("safety shoes", "jambe")] < q["jambe"]:
                    sauver(img, elargir(z, MARGE), split, "safety shoes", "jambe", cnt)

        # 3. negatifs "autres equipements"
        for c in cibles:
            proba = PROBA_AUTRE.get(c, PROBA_AUTRE["default"])
            if cnt[(c, "autre")] >= quota_autre(c) or random.random() > proba:
                continue
            autres = [e for o in EQUIP if o != c for e in b[o]]
            if autres:
                e = random.choice(autres)
                if not equipe_pres(b[c], e):
                    sauver(img, elargir(e, MARGE), split, c, "autre", cnt)

        # 4. negatifs "fond" (chaussures : seulement dans le tiers inferieur)
        for c in cibles:
            if cnt[(c, "fond")] >= q["fond"]:
                continue
            for _ in range(10):
                bw = int(MED[c][0] * W * random.uniform(0.8, 1.3))
                bh = int(MED[c][1] * H * random.uniform(0.8, 1.3))
                if bw < MIN_SIZE or bh < MIN_SIZE or bw >= W or bh >= H:
                    break
                y_min = int(BAS_IMAGE * H) if c == "safety shoes" else 0
                if y_min > H - bh:
                    break
                bx, by = random.randint(0, W - bw), random.randint(y_min, H - bh)
                r = (bx, by, bx + bw, by + bh)
                if not any(chevauche(r, e) for e in toutes):
                    sauver(img, r, split, c, "fond", cnt)
                    break

    print(f"\n=== {split} ===")
    print(f"{'equipement':14s} {'pos':>6s} {'zone':>6s} {'autre':>6s} {'fond':>6s} {'jambe':>6s}")
    for c in cibles:
        print(f"{c:14s} {cnt[(c, 'pos')]:6d} {cnt[(c, 'zone')]:6d} {cnt[(c, 'autre')]:6d} "
              f"{cnt[(c, 'fond')]:6d} {cnt[(c, 'jambe')]:6d}")


if __name__ == "__main__":
    chaussures_seules = "chaussures" in sys.argv
    cibles = ["safety shoes"] if chaussures_seules else EQUIP
    print("Calibration...")
    params = calibrer(cibles)
    params_gilet = calibrer_gilet() if "vest" in cibles else None
    for split in ("train", "valid", "test"):
        traiter_split(split, params, params_gilet, cibles, neg_only=chaussures_seules)
    print("\nTermine : voir le dossier crops_zones/")