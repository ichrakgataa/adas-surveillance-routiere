# Démo ADAS sur vidéo dans Google Colab

Le notebook `ADAS_Google_Colab_Demo.ipynb` fait tourner le système du dépôt sur une vidéo MP4 (jeu vidéo ou caméra embarquée), image par image, sans réentraînement et sans autre modèle téléchargé. Il a été testé de bout en bout ici sur processeur, avec la vidéo de la ville simulée. Le GPU T4 n'a pas pu être testé ici.

## 1. Audit du dépôt (vérifié dans le code)

| Élément | Où | État |
|---|---|---|
| YOLO11n fine-tuné BDD100K | `models/users_yolo11n.pt` (5,5 Mo) | Présent. 10 classes : person, rider, car, bus, truck, bike, motor, traffic light, traffic sign, train |
| Réglage retenu | `models/config.json` | 1 280 px, seuil 0,10 |
| Panneaux HOG + SVM | `models/sign_hog_svm.joblib`, `models/sign_classes.json` | Présent (43 classes GTSRB, allemandes) |
| CNN des panneaux | `sign_cnn.keras` | **Absent du dépôt** (sortie Kaggle seulement) ; le notebook le charge s'il est envoyé |
| MobileNetV2 (fenêtre glissante) | `users_mobilenetv2.keras` | **Absent du dépôt** ; non utilisé (931 ms par image) |
| Démo existante | `demo.py` | YOLO + couloir + alerte, sans suivi |
| M1 bruit, filtre, CLAHE | `projet_cv401.ipynb`, cellule 6 | Fonctions présentes |
| M2 lignes | cellule 12 | Fonctions présentes (`detect_lanes`, `lane_offset`) |
| M3 localisation des panneaux | cellule 30 | `sign_candidates`, `nms` présentes ; `detect_signs` attend le CNN |
| Feux : couleur | cellule 80 | `classify_tl_v2` présente ; la *détection* des feux par YOLO n'est pas évaluée |
| Feux stop | cellule 84 | `brake_state` présente |
| SORT, Kalman, risque | cellule 90 | `SimpleSORT`, `KalmanCV`, `corridor`, `risk_level` présentes |
| Compensation du mouvement de caméra | cellule 92 | `compute_cmc` écrite pour MOT17 (fichiers) ; reprise image par image dans la démo, même méthode (ORB + RANSAC) |
| ISA | cellule 108 | Classe `ISA` présente |
| AEB | — | **Non implémenté** dans le projet (seulement des alertes) ; la démo ajoute un AEB *virtuel*, clairement marqué |
| Métriques | notebook | Toutes calculées avec vérité terrain (BDD100K, GTSRB, TuSimple, MOT17, KITTI) ; impossibles sur une vidéo GTA |

## 2. Lancer

1. Ouvrir https://colab.research.google.com, **Fichier › Importer un notebook**, choisir `ADAS_Google_Colab_Demo.ipynb`.
2. **Exécution › Modifier le type d'exécution › GPU T4**.
3. Exécuter les cellules 1 à 5 : GPU, installation d'Ultralytics (PyTorch n'est pas réinstallé), clonage du dépôt, chargement des fonctions et des modèles.
4. Cellule 6 : choisir la vidéo (`SOURCE = 'upload'`, `'drive'` ou `'url'`).
5. Cellule 7 : réglages. Pour un premier essai, `max_seconds=30`.
6. Cellules 8 et 9 : le traitement. Les morceaux sont enregistrés au fur et à mesure dans `/content/outputs/parts/`. Après une coupure : `resume=True`, puis relancer la cellule 9.
7. Cellules 10 à 12 : aperçu, journal, téléchargement.

**Chemins des modèles :** `/content/adas-surveillance-routiere/models/users_yolo11n.pt` et `.../models/sign_hog_svm.joblib`, après le clonage de la cellule 3. CNN facultatif : déposer `sign_cnn.keras` dans `/content/`.

**Google Drive :** mettre la vidéo dans `Mon Drive/ADAS/`, puis `SOURCE = 'drive'` et `DRIVE_PATH = '/content/drive/MyDrive/ADAS/<nom>.mp4'`. Colab demande l'autorisation d'accès.

**Dépendances :** seulement `ultralytics` à installer. Torch, OpenCV, scikit-learn, SciPy, pandas et ffmpeg sont fournis par Colab.

## 3. Résultats produits

- `outputs/adas_demo.mp4` : la vidéo annotée, avec un panneau latéral (AEB virtuel, usagers dans le couloir, véhicules et feux stop, feux, voies, bruit M1, temps de chaque module, images/s).
- `outputs/detection_log.csv` : une ligne par objet et par image. Colonnes : timestamp_s, frame_id, aeb_state, yolo_ms, total_ms, classe, confidence, track_id, x, y, w, h, risque.
- `outputs/performance_summary.txt` : temps par image, nombre de détections par classe, nombre de pistes, part du temps passée dans chaque état de l'AEB virtuel. **Aucune précision ni aucun rappel**, faute de vérité terrain.

## 4. Fonctionnalités, dans l'ordre où elles tournent

| Fonctionnalité | Ce qui est affiché | Statut |
|---|---|---|
| Détection (YOLO11n, image brute) | Boîtes, classe, score | Opérationnelle ; seuls piétons et cyclistes sont évalués dans le rapport |
| Cyclistes | Personne qui chevauche un vélo ou une moto | Règle de `demo.py` |
| M1 | Type de bruit et σ estimé, temps | Opérationnelle (appliquée à M2 et M3, pas à YOLO, comme dans le notebook) |
| M2 | Lignes, écart au centre de la voie | Opérationnelle ; fragile dans les virages et sur marquage effacé |
| M3 + ISA | Panneau et limite | **Désactivé par défaut** (`signs=False`) : GTSRB ne connaît que les panneaux allemands |
| Suivi | Numéro de chaque piéton, trace des positions passées | Opérationnelle |
| Prédiction | Flèche vers la position prédite à 1 s | Opérationnelle ; vitesse constante, compensation de caméra affine |
| Risque | Vert OK, orange RISQUE CROISEMENT, rouge DANS LE COULOIR | Règle du notebook ; couloir fixe dans l'image |
| Feux | Couleur du feu détecté | Classifieur opérationnel ; détecteur non évalué |
| Feux stop | « freinage probable » sur la voiture devant | Opérationnelle (règle de couleur) |
| AEB virtuel | NORMAL / WARNING / BRAKING | **Règle de démo** : BRAKING si un usager proche reste 0,2 s dans le couloir |

## 5. Limites à dire

- Résultat qualitatif : pas de vérité terrain dans une vidéo de jeu ou YouTube.
- Un jeu vidéo (GTA) est une image de synthèse : écart avec BDD100K.
- Le couloir est un trapèze fixe et ne suit pas les virages.
- L'AEB virtuel n'est qu'un affichage : rien n'est piloté.
- Le notebook ne télécharge pas de vidéos YouTube : utilisez une vidéo que vous avez le droit de télécharger et d'utiliser.
- Le SVM a été enregistré avec scikit-learn 1.6.1 : un avertissement de version peut s'afficher. Il est sans effet sur le chargement testé ici.
