# Vidéos de démonstration

Les trois vidéos montrent le système complet, avec toutes ses extensions et les améliorations (panneaux M3 v2, feux par CNN). Sur les deux vidéos nord-américaines (caméra de jour et GTA), la lecture des panneaux est désactivée : le CNN est appris sur des panneaux européens (GTSRB) et y lisait des panneaux qui n'existent pas. Le panneau de droite l'indique.

| Vidéo | Ce qu'elle montre | Mesure |
|---|---|---|
| `demo_finale_ville_simulee.mp4` | Ville simulée dans Gazebo (40 s) : piétons suivis, voies, feux, feux stop ; les limitations 50 et 30 sont lues et l'ISA les applique | Mesurée avec la vérité terrain du simulateur : voir `tests/avant_apres/` (panneaux 0 % → 43 %, faux panneaux 23 → 4) |
| `demo_finale_camera_jour.mp4` | 45 s d'une vraie caméra embarquée, de jour, en ville : un piéton traverse devant le véhicule, l'AEB virtuel passe en BRAKING ; piétons suivis avec leur trajectoire, voies | Qualitative (pas de vérité terrain) |
| `demo_finale_gta_nuit.mp4` | 45 s d'une ville de nuit (jeu GTA 5, Los Santos) : piétons suivis, feux lus vert ou rouge, alertes | Qualitative (pas de vérité terrain) |

**À lire avant de juger les vidéos.**

- Une vidéo sans vérité terrain est **qualitative** : elle montre le système en exécution, pas sa performance. Les chiffres du projet viennent du test BDD100K (F1 0,654 [0,634 ; 0,671]).
- L'**AEB virtuel** est une règle de démonstration : il ne connaît ni la vitesse du véhicule ni la distance.
- Les panneaux sont lus par un CNN appris sur des panneaux allemands (GTSRB) : ils ne sont évalués que sur la ville simulée, aux panneaux européens.

## Sources des vidéos tierces

Les deux extraits de 45 s viennent de vidéos publiques, utilisées ici à titre de démonstration académique :

- caméra de jour : vidéo YouTube « Defensive Driving: Pedestrians – Part 1 » (titre visible dans l'enregistrement) ; lien noté pendant le projet : https://www.youtube.com/watch?v=W2okIcylWWs (chaîne « Ultimate Driving Education »)
- GTA de nuit : vidéo YouTube « GTA 5 Relaxing Driving Tour | Realistic Drive w/ Steering Wheel » (titre visible dans l'enregistrement, extrait pris vers 1:17 de la vidéo)

La ville simulée est la nôtre (monde Gazebo dans `tests/banc_3d/monde/`).
