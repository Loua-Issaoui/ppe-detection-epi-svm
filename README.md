# Détection du port des EPI par Machine Learning

Système de vision par ordinateur qui vérifie si une personne porte ses **équipements de protection individuelle (EPI)** : casque, gilet, lunettes, gants et chaussures de sécurité. Pour chaque image, le système localise les zones du corps, décide si l'équipement est **porté**, **manquant** ou **non visible**, puis rend un verdict de conformité.

## Exemples

| Conforme | Casque tenu à la main, non porté | Lunettes portées, casque manquant |
|---|---|---|
| Conforme | Casque tenu à la main, non porté | Lunettes portées, casque manquant |
| ![Conforme](images/exemple_conforme.jpg) | ![Casque en main](images/exemple_casque_en_main.jpg) | ![exempe](images/exemple.jpg) |

Le deuxième exemple montre l'intérêt de l'approche par zones du corps : le casque est bien présent dans l'image, mais il n'est pas sur la tête, donc le système le déclare **manquant**.

## Approche

Plutôt que de détecter les équipements sur toute l'image, le système pose une question précise pour chaque zone du corps : *« l'équipement attendu est-il présent ici ? »*. Cela permet de détecter l'**absence** d'un EPI, qui est l'objectif d'un système de sécurité.

```
Image ──► MediaPipe Pose ──► Zones du corps ──► Features ──► 5 SVM ──► Verdict
          (ou détection       (tête, yeux,       HOG +         (1 par     CONFORME /
           du visage)          mains, torse,     HSV + LBP     EPI)       NON CONFORME /
                               pieds)                                     À VÉRIFIER
```

### Dataset
Images annotées au format YOLO provenant de **Roboflow** (classes : casque, gilet, lunettes, gants, chaussures de sécurité, visière), réparties en train / valid / test.

### 1. Construction des exemples — `prepare_zones.py`
À partir des annotations YOLO, le script fabrique pour chaque équipement :
- **Positifs** : l'équipement porté (découpe de la boîte annotée).
- **Négatifs « zone »** : la zone du corps où l'équipement *devrait* se trouver mais est absent. Sa position est estimée par une **calibration statistique** des positions relatives des équipements par rapport au gilet (ou au casque).
- **Négatifs difficiles** : autres équipements, morceaux de fond et, pour les chaussures, bas de pantalon et sol à côté du pied.

### 2. Entraînement — `train_svm.py`
- Extraction de caractéristiques sur des images 64×64 :
  - **HOG** (forme et contours),
  - **histogramme HSV** (couleur, utile pour les gilets fluorescents),
  - **LBP** (texture).
- Pipeline `StandardScaler` + `SVC` avec pondération des classes.
- Sélection des hyperparamètres (noyau linéaire/RBF, C) sur le jeu de validation, évaluation finale sur le jeu de test.

### 3. Détection — `detect_absence.py`
- Estimation de la pose avec **MediaPipe Pose** ; détection du visage en secours pour les gros plans.
- Calcul de la zone de chaque équipement à partir des points du corps (yeux, poignets, épaules, hanches, chevilles).
- Score SVM moyenné sur plusieurs cadrages (recherche sur 27 cadrages pour les gants, petits et mal localisés).
- Seuil de décision réglable par équipement et verdict final :
  - **CONFORME** : tous les EPI obligatoires sont portés,
  - **NON CONFORME** : au moins un EPI manque,
  - **À VÉRIFIER** : un EPI obligatoire n'est pas visible.

## Résultats (jeu de test)

| Équipement | Accuracy | F1 macro | ROC-AUC | Absences détectées |
|---|---|---|---|---|
| Casque | 89,6 % | 0,896 | 0,966 | 91,5 % |
| Gilet | 89,8 % | 0,895 | 0,952 | 90,8 % |
| Chaussures de sécurité | 91,0 % | 0,898 | 0,968 | 96,2 % |
| Gants | 84,9 % | 0,848 | 0,925 | 83,4 % |
| Lunettes | 80,5 % | 0,804 | 0,906 | 69,3 % |

Le meilleur réglage est un **SVM à noyau RBF** pour les 5 équipements.

### Limites et pistes d'amélioration
- **Lunettes** : 30,7 % des absences sont manquées. Les lunettes sont petites et proches visuellement de l'œil nu à 64×64 pixels ; une résolution plus élevée de la zone des yeux ou un CNN léger amélioreraient ce résultat.
- **Surapprentissage** : l'accuracy d'entraînement atteint 100 % pour 4 modèles. Une régularisation plus forte (C plus petit) ou plus de négatifs variés réduiraient l'écart avec le test.
- **Comparaison** avec un détecteur deep learning (YOLO) comme référence.

## Structure du projet

```
├── prepare_zones.py     # construction du dataset (positifs / négatifs par zone)
├── train_svm.py         # extraction des features + entraînement des 5 SVM
├── detect_absence.py    # détection sur de nouvelles images + verdict
├── requirements.txt
└── images/              # exemples de résultats
```

Le dataset, les découpes et les modèles entraînés ne sont pas inclus dans le dépôt en raison de leur taille.

## Utilisation

```bash
pip install -r requirements.txt

# 1. Placer le dataset YOLO dans dataset/ (train, valid, test)
python prepare_zones.py

# 2. Entraîner les 5 modèles (sauvegardés dans models/)
python train_svm.py

# 3. Analyser les images de tests_images/ (résultats dans results/)
python detect_absence.py
python detect_absence.py photo1.jpg photo2.jpg
```

## Technologies
Python · Scikit-learn · OpenCV · MediaPipe · scikit-image · NumPy

## Auteure
**Loua Issaoui** — Élève ingénieure en électronique industrielle, ENISo
[LinkedIn](https://www.linkedin.com/in/loua-issaoui-4474a0363)
