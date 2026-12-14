# Système intelligent de surveillance routière (ADAS)

> **English summary.** A camera-based driver-assistance pipeline built for a computer vision course: lane detection, traffic sign recognition, pedestrian and cyclist detection, and a fused dashboard. Every module compares a classical method with a deep-learning one, every setting is chosen on a validation set, and every number below comes from a held-out test set. Five extensions add traffic lights, brake lights, tracking with camera-motion compensation, speed-limit memory and camera + LiDAR fusion, plus an MLOps layer (drift detection, active learning, validation gate, MLflow). The whole pipeline runs end to end in one Kaggle notebook.

## Résultats principaux (version 12, ensemble de test)

Version 12 du notebook = version Kaggle n° 15 (les versions Kaggle 13 et 14 ont échoué sur deux bugs, corrigés). Le notebook du dépôt est la version exécutée sur Kaggle, avec toutes ses sorties (environ 36 Mo). Entre crochets : intervalle de confiance à 95 % (bootstrap sur les images, comme PASCAL VOC et ILSVRC).

| Module | Mesure | Méthode classique / de base | Méthode retenue |
|---|---|---|---|
| M1 Prétraitement | PSNR, sel et poivre 8 % | 24,2 dB (gaussien fixe) | **32,1 dB** (filtre adaptatif) |
| M2 Voies (TuSimple, 300 images) | 2 voies correctes | 4,7 % (Canny + Hough) | **25,5 %** (top-hat + Hough) |
| M3 Panneaux (GTSRB, 12 630 images) | Accuracy · sous bruit fort (σ = 40) | 92,3 % · 63,4 % (HOG + SVM) | **98,5 % · 93,4 %** (CNN) |
| M4 Piétons et cyclistes (BDD100K, 500 images, 1 935 personnes) | F1 · rappel | 0,137 [0,12–0,16] · 9,9 % (fenêtre glissante + MobileNetV2) | **0,654 [0,63–0,67] · 80,1 % [78–82]** (YOLO11n réentraîné) |
| M4, rappel par distance | éloignés · proches | 0,1 % · 45 % | **70,4 % · 90,5 %** |
| M4, temps par image (GPU T4) | ms | 931 ms | **21 ms** |
| M5 Pipeline complet | images par seconde | 0,8 | **5,5** |

| Extension | Résultat |
|---|---|
| Feux tricolores (2 383 feux, étiquettes officielles BDD100K) | 67,9 % justes, F1 macro 0,593 (48 feux vérifiés à la main donnaient 84 %, trop optimiste) |
| Freinage du véhicule devant (48 véhicules vérifiés à la main) | 66 % justes sur les cas lisibles |
| Suivi SORT + compensation du mouvement de la caméra (MOT17) | Erreur de position prédite à 1 s : 0,17 [0,16–0,19] hauteur de piéton, contre 0,23 [0,20–0,27] pour « piéton immobile » ; à 2 s, pas de différence nette |
| ISA, mémoire de la limitation de vitesse | Changements de limite erronés : 7 → 0 ; limite juste 97,9 % du temps |
| Fusion caméra + LiDAR (KITTI) | YOLO + distance LiDAR : 84 % des usagers trouvés, distance à 7–13 cm près (caméra seule : 0,4–1,3 m) |
| MLOps : détection de dérive (MMD sur embeddings ResNet50) | 5 scénarios dégradés détectés sur 5, aucune alerte sur le témoin (p = 0,96) ; sur 8 semaines simulées, alerte dès la semaine 5, chute nette du F1 en semaine 8 |
| MLOps : apprentissage actif (1 200 images annotées, 5 graines) | 72,6 % → 84,2 % (incertitude, écart-type < 0,1 point), contre 82,6 % ± 0,6 au hasard |

**Robustesse de YOLO en conditions réelles** (étiquettes officielles `weather` / `timeofday` de BDD100K, images jamais vues par YOLO, F1) : jour clair 0,689 [0,654–0,720] · nuit claire 0,646 [0,609–0,681] · pluie de jour 0,664 [0,629–0,697] · neige de jour 0,662 [0,630–0,690] · pluie de nuit 0,627 [0,578–0,679] (72 images).

**Les écarts sont-ils réels ?** Le notebook calcule l'intervalle de confiance de l'écart lui-même ([`robustesse_ecarts.csv`](results/tableaux/robustesse_ecarts.csv)) : jour − nuit = +0,043 [−0,007 ; +0,091], donc **pas prouvé** ; jour − pluie de nuit = +0,063 [+0,002 ; +0,122], seul écart net. Sur le test principal, la circulation dense est même meilleure que le jour (+0,055).

Robustesse sur le test principal (150 images par condition) : jour 0,641 [0,61–0,67] · nuit 0,599 [0,56–0,64] · circulation dense 0,696 [0,68–0,72] · pluie simulée 0,638 [0,61–0,67] · brouillard simulé 0,628 [0,59–0,66].

Tous les tableaux produits par le notebook (version 12) sont dans [`results/tableaux/`](results/tableaux/), les figures dans [`results/figures/`](results/figures/), le rapport et la présentation de soutenance dans [`docs/`](docs/).

## Le système en exécution

| Démonstration | Ce qu'elle fait | Dossier |
|---|---|---|
| **Google Colab (GPU T4)** | Le système complet sur une vidéo MP4 (fichier, Drive ou lien) : voies, usagers suivis, position prévue à 1 s, feux, feux stop, alertes, temps de chaque module. Rien n'est réentraîné : les fonctions sont lues dans `projet_cv401.ipynb`. Sortie : vidéo annotée, journal CSV, résumé | [`demo_colab/`](demo_colab/) |
| **ONNX sur processeur** | YOLO11n exporté en ONNX (10 Mo, NMS incluse), sans PyTorch, environ 9 images/s à 640 px ; affiche la vérité terrain et le rappel en direct sur la vidéo de la ville simulée | [`demo_onnx/`](demo_onnx/) |
| **Vidéos** | Le système complet avec les améliorations : ville simulée (mesurée), vraie caméra de jour et GTA 6 de nuit | [`videos/`](videos/) |

Les vidéos sans vérité terrain sont qualitatives. L'« AEB virtuel » des démonstrations est une règle d'affichage (usager proche dans le couloir pendant 0,2 s), pas un freinage évalué : il ne connaît ni la vitesse ni la distance.

## Tests hors du notebook : une ville simulée avec vérité terrain

Le dossier [`tests/banc_3d/`](tests/banc_3d/) contient une ville construite dans Gazebo Harmonic, où le simulateur donne la boîte exacte de chaque objet. Piétons : rappel 0,962 de jour, aucune fausse alerte sur 201 images ; freinage en boucle fermée : arrêt à environ 13,5 m. Surtout, le banc a révélé que M3 ne localisait **aucun** des 86 panneaux : l'ouverture morphologique 5 × 5 efface l'anneau rouge des petits panneaux. Détails : [`tests/LISEZMOI.md`](tests/LISEZMOI.md).

## Après la soutenance : améliorations mesurées

| Faiblesse | Changement | Résultat | Statut |
|---|---|---|---|
| M3 ne localise pas les petits panneaux | Sans l'ouverture 5 × 5 | Panneaux ≥ 25 px : 0 % → **93,3 %** (banc 3D) | Gardé |
| M3 voit des panneaux sur des piétons, véhicules, feux | Rejet des candidats situés dans une boîte YOLO | Faux panneaux : 34 → **3** (banc 3D) | Gardé |
| M3 lent | Appel direct du CNN au lieu de `predict()` | Classement : 63 → **22 ms** (CPU) | Gardé |
| Piétons lointains | Image entière à 1 600 ou 1 920 px ; passes zoomées ; tuiles | BDD100K (500 images jamais vues) : 1 920 px trouve **+4,8 points** de lointains [+2,1 ; +7,5], mais le F1 baisse de 2,4 points et le temps double ; les autres variantes ne font pas mieux | Non retenu : la configuration de base garde le coût le plus bas |
| Feux | Petit CNN appris (moitié A des feux) | BDD100K, 2 383 feux : **67,9 % → 79,6 %**, écart +11,9 points [+9,2 ; +14,3] | Gardé (démo Colab) |

Détails, correction et notebook de mesure : [`ameliorations/LISEZMOI.md`](ameliorations/LISEZMOI.md). La démo Colab utilise la version corrigée de M3 (`signs_v2=True`) et le CNN des feux (`models/feux_cnn.keras`).

## Démo finale

Les vidéos de démo finale montrent le système complet, avec toutes ses extensions et les améliorations (panneaux M3 v2, feux par CNN). Comparé à la version précédente sur les mêmes images de la ville simulée, où la position exacte de chaque objet est connue : panneaux lus **0 % → 43 %** (93,3 % des panneaux de 25 px et plus), faux panneaux **23 → 4**, limitation de vitesse enfin lue ; piétons et alertes identiques. Sur les feux de synthèse, les règles de couleur restent meilleures (88,4 % contre 83,9 %) ; sur de vrais feux, le CNN gagne (79,6 % contre 67,9 %). Vidéos dans [`videos/`](videos/), mesures dans [`tests/avant_apres/`](tests/avant_apres/), résumé dans [`docs/demo_finale_avant_apres.pdf`](docs/demo_finale_avant_apres.pdf).

## Démonstration en une commande

```bash
pip install -r requirements.txt
python demo.py --source ma_video.mp4        # ou une image, ou 0 pour la webcam ; ajouter --show pour afficher
```

La démo charge le YOLO11n réentraîné (`models/users_yolo11n.pt`) avec la taille d'image et le seuil choisis sur la validation (`models/config.json` : 1 280 px, seuil 0,10). Elle dessine les piétons et cyclistes, le couloir devant le véhicule, une alerte quand quelqu'un y entre, et le nombre d'images par seconde. Le résultat est écrit dans `demo_output/`. Sur un portable sans GPU, comptez quelques images par seconde.

## Reproduire tous les résultats (Kaggle)

1. Importer `projet_cv401.ipynb` dans un notebook Kaggle.
2. Paramètres : **GPU T4 x2**, **Internet On**.
3. Ajouter les 6 datasets en Input :
   - GTSRB : `meowmeowmeowmeowmeow/gtsrb-german-traffic-sign`
   - BDD100K au format YOLO : `a7madmostafa/bdd100k-yolo`
   - TuSimple : `manideep1108/tusimple`
   - MOT17 : `ahmedsamir1598/mot17challenge`
   - KITTI 3D Object Detection (image_2, velodyne, calib, label_2), trouvé automatiquement dans `/kaggle/input`
   - Étiquettes officielles de BDD100K : `solesensei/solesensei_bdd100k` (météo réelle et évaluation des feux ; sans lui, ces deux parties sont sautées)
4. **Save Version → Save & Run All** : environ 8 h sur Kaggle (dont 2 h de réentraînement de YOLO et plus d'une heure de lecture de GTSRB). Les résultats sont écrits dans `/kaggle/working/figures`, `models` et `mlops`.

**Refaire seulement la météo réelle et les feux (15 min).** `complement_meteo_feux.ipynb` reprend un YOLO11n déjà entraîné sans rien réentraîner. Dans Kaggle : ajouter en Input `solesensei/solesensei_bdd100k`, activer **GPU** et **Internet On**, puis **Save & Run All**. Il n'a pas besoin du notebook principal : il clone ce dépôt pour y prendre `models/users_yolo11n.pt`, les listes d'images vues par YOLO (`results/yolo_entrainement/train.txt`, `val.txt`, exclues de l'évaluation) et le réglage retenu (`results/tableaux/m4bis_choix_validation.csv`). Hors de Kaggle, il tourne depuis un clone du dépôt si les étiquettes et images BDD100K sont dans `./data`.

Les poids du CNN des panneaux et du MobileNetV2 (50 Mo) ne sont pas dans le dépôt : le notebook les recrée.

## Méthode

- **Validation puis test.** Chaque réglage (seuil, taille d'image, règle d'alerte, prétraitement) est choisi sur un ensemble de validation ; le test ne sert qu'à mesurer, jamais à choisir. Pour GTSRB, les images d'un même panneau filmé restent du même côté du découpage, pour éviter la fuite de données.
- **Coût des erreurs.** Un piéton manqué coûte 5 fois plus qu'une fausse alerte : les seuils minimisent `5 × manqués + 1 × fausses alertes`, pas l'accuracy.
- **Mesurer avant de corriger, et garder les résultats négatifs ou instables.** Exemples tirés du notebook :
  - Le prétraitement M1 fait baisser le F1 de YOLO en validation (nuit : 0,676 → 0,616) et sur le test dans 4 conditions sur 5 (égal dans la 5e) : il est retiré devant YOLO.
  - La confirmation des alertes (2 images sur 3, maintien 2 images, seuil 0,15) n'est pas stable d'un entraînement à l'autre : en version 11, elle augmentait les fausses détections sur le test (5,5 → 7,3 par image) ; en version 12, elle les réduit (7,0 → 4,6 par image) pour un rappel presque identique (0,583 → 0,562). Son gain en validation reste faible dans les deux cas.
  - Une vitesse amortie pour prédire le mouvement des piétons ne fait pas mieux que la vitesse constante sur le test.
  - Les feux semblaient justes à 84 % sur 48 feux vérifiés à la main ; sur 2 383 feux étiquetés, c'est 67,9 %. La variante choisie sur une moitié des feux ne gagne que 1,4 point sur l'autre moitié.
- **Sensibilité au coût.** Refaire le choix avec un ratio de 1:1 à 20:1 ([`m4bis_sensibilite_cout.csv`](results/tableaux/m4bis_sensibilite_cout.csv)) : la taille 1 280 px gagne toujours, seul le seuil bouge (0,30 à 0,05). Maximiser le F1 (seuil 0,20 : 0,747 en validation, contre 0,681 au seuil retenu) coûterait 8 points de rappel et 11 sur les piétons éloignés : notre F1 plus bas est un choix de sécurité.

## Structure

```
projet_cv401.ipynb        notebook complet (M1–M5, 5 extensions, MLOps)
complement_meteo_feux.ipynb  refaire seulement la météo réelle et les feux (15 min, sans réentraîner)
demo.py                   démo temps réel (YOLO11n)
requirements.txt
models/                   YOLO11n réentraîné, HOG + SVM, classes GTSRB, CNN des feux, réglages de la démo
results/tableaux/         tous les CSV produits par le notebook (version 12)
results/figures/          figures principales
results/evaluation_manuelle/  vérification à la main des feux et du freinage
results/yolo_entrainement/    courbes d'entraînement de YOLO11n, listes des images d'entraînement et de validation
mlops/                    détection de dérive (Evidently), journal MLflow, décision de réentraînement
demo_colab/               le système complet sur une vidéo, dans Google Colab
demo_onnx/                démo ONNX sur processeur, avec vérité terrain
videos/                   les trois vidéos de démo finale (et les sources des extraits)
tests/banc_3d/            ville simulée Gazebo : monde, scripts, résultats
tests/videos_reelles/     journaux des démonstrations sur vidéos réelles
ameliorations/            améliorations après la soutenance, leurs mesures, notebook Kaggle
docs/                     rapport et présentation de soutenance (PDF)
```
## Limites connues

- Les modèles publiés sur BDD100K trouvent environ 60 % des personnes. La porte de validation de la détection exige donc un rappel ≥ 0,80 sur les piétons proches (90,5 % atteint), et non F1 ≥ 0,80.
- Les règles HSV confondent un boîtier de feu peint en jaune avec un feu orange, et le plastique rouge d'un feu éteint avec un freinage.
- À 2 s, aucune méthode de prédiction ne bat nettement l'hypothèse « piéton immobile ».
- La nuit coûte environ 4 points dans les deux mesures (test principal : 0,641 contre 0,599 ; conditions réelles : 0,689 contre 0,646), mais l'intervalle de l'écart contient 0 : ce n'est pas prouvé. Seule la pluie de nuit est nettement plus difficile que le jour clair.
- Le seuil bas (0,10) trouve plus de piétons mais donne une précision de 0,55 : environ une détection sur deux est une fausse alerte.
- Les feux : 67,9 % justes seulement ; « vert » est souvent lu « éteint » et « éteint » lu « orange ». Les règles de couleur HSV ne suffisent pas : un petit CNN appris fait 79,6 % (`ameliorations/`), mais il lit moins bien l'orange (53,8 %).
- La localisation des panneaux du notebook rate les petits panneaux et prend des vêtements ou des feux arrière pour des panneaux ; corrigée dans `ameliorations/` et la démo Colab, mesurée seulement sur le banc 3D.
- Le système complet n'est pas en temps réel : 182 ms par image sur T4 dans le notebook (132 ms sans les panneaux sur Colab).
- Rien n'a été validé sur un vrai véhicule.

## Usage de l'IA

Le code et la rédaction ont été réalisés avec l'aide d'un assistant IA (Claude, Anthropic). Les choix de méthode, les exécutions et la vérification des résultats sont les nôtres.

---

© 2026 Ichrak Gataa. Voir [LICENSE](LICENSE).
