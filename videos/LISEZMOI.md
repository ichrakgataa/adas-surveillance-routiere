# Vidéos de démonstration

| Vidéo | Ce qu'elle montre | Mesure |
|---|---|---|
| `demo_finale_ville_simulee.mp4` | **Démo finale** : le système complet avec les améliorations dans la ville simulée ; les limitations 50 et 30 sont lues | Voir `tests/avant_apres/` : panneaux 0 % → 43 %, faux panneaux 23 → 4 |
| `demo_finale_gta6_nuit.mp4` | Le système complet avec les améliorations sur 22 s de GTA 6 de nuit : feux lus vert ou rouge | Qualitative |
| `ville_simulee_verite_terrain.mp4` | Ville simulée dans Gazebo : les boîtes blanches sont les positions exactes données par le simulateur ; rappel et précision recalculés à chaque image. Modèle ONNX, 640 px, seuil 0,25 | Rappel 0,62, précision 0,98 sur 201 images |
| `ville_simulee_pipeline_complet.mp4` | Le pipeline complet (M1 → M5) sur la même ville : voies, piétons, panneaux, alertes | Qualitative |
| `ville_simulee_panneaux_m3_v2.mp4` | Le système avec la version corrigée de M3 : les limitations 50 et 30 sont lues | Voir `ameliorations/` |
| `extrait_camera_embarquee_jour_15s.mp4` | 15 s d'une vraie caméra embarquée, traitées sur Google Colab (GPU T4) : un piéton traverse, l'AEB virtuel passe à BRAKING | Qualitative (pas de vérité terrain) ; YOLO 17,9 ms par image |
| `extrait_gta_nuit_15s.mp4` | 15 s d'une ville de nuit (GTA 6) : feux lus, piétons suivis, alerte anticipée | Qualitative (pas de vérité terrain) |

**À lire avant de juger les vidéos.**

- Les vidéos sans vérité terrain sont **qualitatives** : elles montrent le système en exécution, pas sa performance. Les chiffres du projet viennent du test BDD100K (F1 0,654 [0,634 ; 0,671]).
- L'**AEB virtuel** est une règle de démonstration : il ne connaît ni la vitesse du véhicule ni la distance, et il alerte aussi à l'arrêt devant un passage piéton.
- Les panneaux sont désactivés sur les vidéos réelles : le CNN a appris des panneaux allemands (GTSRB).

## Sources des vidéos tierces

Les extraits (15 s, et 22 s pour la démo finale GTA 6) viennent de vidéos publiques, utilisées ici à titre de démonstration académique :

- Caméra embarquée, de jour : « Driving ASSERTIVE But DEFENSIVE With Pedestrians! », chaîne YouTube « Ultimate Driving Education », https://www.youtube.com/watch?v=W2okIcylWWs
- GTA 6 de nuit : « Just driving around Leonida | GTA 6 [4K HDR] », chaîne YouTube « DayDream Gaming », https://www.youtube.com/watch?v=JOWgAFCzon0

Les vidéos de la ville simulée sont les nôtres (monde Gazebo dans `tests/banc_3d/monde/`).
