# Démo finale : avant / après les améliorations

Le système complet (YOLO11n, voies, suivi et prédiction à 1 s, feux, feux stop, ISA, alerte) tourne en deux versions sur les mêmes images. Seuls changent la localisation des panneaux (M3 v2) et la lecture des feux (CNN appris, `models/feux_cnn.keras`).

## Ville simulée (201 images, vérité terrain du simulateur)

| Mesure | Avant (version initiale) | Après (améliorations) |
|---|---|---|
| Panneaux lus correctement (86 vus) | 0 % | 43 % (93,3 % des panneaux ≥ 25 px) |
| Faux panneaux | 23 | 4 |
| Limitation de vitesse (ISA) | jamais lue | 50 dès 1,6 s, puis 30 à 23,2 s |
| Feux (boîtes YOLO comparées à la vérité, 155) | 88,4 % (rouge 97,4 %, vert 79,7 %) | 83,9 % (rouge 71,1 %, vert 96,2 %) |
| Piétons et alertes | 4 WARNING, 2 BRAKING | identique (même YOLO) |
| Temps total par image (processeur) | 297 ms | 309 ms |

Sur ces feux de synthèse, les règles de couleur font mieux que le CNN. Sur 2 383 vrais feux de BDD100K, le CNN fait 79,6 % contre 67,9 % (écart prouvé, voir `ameliorations/`) : le CNN est gardé parce que la décision se prend sur des données réelles.

## Jeu GTA de nuit (22 s, qualitatif)

Sur 110 images : feux lus « éteint » 173 → 94 ; « vert » 12 → 67 ; « rouge » 0 → 25. Panneaux détectés (tous faux, la scène n'a pas de panneaux GTSRB) : 90 → 22.

## Fichiers

- `compare_bench.py` : les deux versions sur la ville simulée, mesures et vidéo côte à côte ; `setup_pipes.py` : les deux configurations.
- `compare_video.py` : la même comparaison sur une vidéo (sans vérité terrain).
- `mesures_AVANT.csv`, `mesures_APRES.csv` : toutes les mesures image par image.
- `demo_finale_video.py` : la vidéo de démo finale (version améliorée seule).
- Vidéos : `videos/demo_finale_ville_simulee.mp4`, `videos/demo_finale_camera_jour.mp4`, `videos/demo_finale_gta_nuit.mp4` (version améliorée seule ; les mesures GTA ci-dessus portent sur 22 s de cet extrait). Résumé : `docs/demo_finale_avant_apres.pdf`.

Les scripts utilisent les chemins de la machine où ils ont tourné ; ils s'appuient sur `demo_colab/core_pipeline.py`.
