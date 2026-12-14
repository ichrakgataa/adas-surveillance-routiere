# Tests en dehors du notebook

## `banc_3d/` · ville simulée avec vérité terrain (Gazebo Harmonic)

Sur une vraie route, on ne connaît pas la position exacte de chaque objet et on ne peut pas tester un freinage. Ce banc construit une ville dans Gazebo Harmonic (gz-sim 8) : une caméra de boîtes englobantes donne la boîte exacte de chaque objet. 201 images, 40 s, 5 piétons, 2 feux, 2 panneaux de limitation, 2 voitures.

| Module | Résultat sur le banc |
|---|---|
| Piétons (YOLO11n, 1 280 px, seuil 0,10) | Jour : rappel 0,962, précision 0,626, F1 0,758 · nuit simulée : rappel 0,698 · pluie simulée : 0,920 · brouillard simulé : 0,939 |
| Alertes (usager dans le couloir) | 3 sur 3, aucune fausse alerte sur 201 images |
| Voies (M2) | Lignes trouvées dans 100 % des images, erreur médiane 4 à 6 px |
| Feux (classifieur HSV, sur la boîte exacte) | Rouge 96,5 %, vert 99,1 % |
| Feux stop (sur la boîte exacte) | 200 sur 201 (allumés) et 69 sur 69 (éteints) |
| Panneaux (M3 du notebook) | **0 sur 86 localisés** : défaut trouvé et corrigé, voir `ameliorations/` |
| Freinage en boucle fermée | Arrêt à environ 13,5 m du piéton, aucun freinage injustifié |

- `monde/` : le monde Gazebo (`scenario.sdf`) et les textures des panneaux.
- `scripts/` : enregistrement (`rec_full.py`), évaluation (`evaluate_sim.py`), boucle fermée (`aeb_bridge.py`, `aeb_brain.py`), pipeline M5 (`m5.py`, `run_m5.py`) ; `nbfuncs.py` contient les fonctions du notebook utilisées.
- `resultats/` : tous les CSV.

**Limite** : images de synthèse, un seul scénario. Le banc sert à trouver des défauts et à vérifier des corrections, pas à remplacer le test BDD100K.

## `videos_reelles/` · journaux des démonstrations

Les journaux complets des deux vidéos réelles montrées en soutenance (une ligne par objet et par image, et un résumé). Pas de vérité terrain : aucun F1 n'y est calculé.

| Dossier | Vidéo | Matériel | Résumé |
|---|---|---|---|
| `dashcam_jour/` | Caméra embarquée, jour, 60 s | Colab, GPU T4 | YOLO 17,9 ms ; total 132 ms (7,6 images/s, sans panneaux) ; 216 piétons ou cyclistes suivis |
| `gta_nuit/` | Jeu GTA 5, nuit, 92 s | Processeur | YOLO 212 ms ; 118 piétons ou cyclistes suivis ; alerte sur 6 % des images |
