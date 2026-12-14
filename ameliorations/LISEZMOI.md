# Améliorations après la soutenance

Trois faiblesses relevées pendant la soutenance ont été reprises : la localisation des panneaux (M3), les piétons lointains et la lecture des feux. Chaque changement est **mesuré** avant d'être gardé, et les résultats négatifs sont conservés.

| Faiblesse | Changement | Où c'est mesuré | Résultat | Statut |
|---|---|---|---|---|
| M3 ne localise pas les petits panneaux | Suppression de l'ouverture 5 × 5 qui effaçait l'anneau rouge fin | Ville simulée (Gazebo), 86 panneaux avec position exacte | Panneaux de 25 px et plus : **0 % → 93,3 %** trouvés et bien lus ; 15–25 px : 0 % → 30,8 % | Gardé |
| M3 voit des panneaux sur les piétons, les véhicules et les feux | Un candidat dont le centre est dans une boîte YOLO (personne, véhicule, feu, conf ≥ 0,3) est rejeté | Même banc, 201 images | Faux panneaux : 23 (notebook) → 34 (sans ouverture) → **3** (avec le filtre) | Gardé |
| M3 est lent (104 ms dans le pipeline) | Appel direct du CNN au lieu de `model.predict()` de Keras | Même banc, CPU, images avec candidats | Classement des vignettes : **63 → 22 ms** (médiane) | Gardé |
| Piétons lointains (70,4 % sur le test) | Passes zoomées : bande de l'horizon (`+zoom`) ou 4 tuiles (`+tuiles`) en plus de l'image entière | Ville simulée | **Négatif** : rappel 0,962 → 0,939 / 0,948 ; précision 0,626 → 0,436 / 0,363 ; temps × 1,7 / × 5 | Non gardé sur le banc ; à mesurer sur BDD100K |
| Piétons lointains | Image entière à 1 600 ou 1 920 px au lieu de 1 280 (de 640 à 1 280 px, les lointains étaient passés de 52,6 % à 73,3 % en validation) | BDD100K | **À lancer sur Kaggle** | En attente |
| Feux (67,9 % avec des règles HSV) | Petit CNN appris sur la moitié A des feux | BDD100K, moitié B (2 383 feux) | **À lancer sur Kaggle** | En attente |

Avec la version corrigée de M3, la limitation de vitesse (ISA) passe à 50 à t = 2,2 s puis à 30 à t = 23,2 s sur le banc ; avec la version du notebook, aucun panneau n'était lu.

## Une correction

Notre présentation expliquait la lenteur de M3 par le fait qu’il « classe les panneaux un par un ». C'est faux : `detect_signs` (cellule 30 du notebook) classe déjà toutes les vignettes d'une image en un seul lot. Le coût vient surtout de `model.predict()`, qui a un coût fixe à chaque appel même pour quelques vignettes. Un appel direct `model(x, training=False)` le réduit d'environ trois fois.

## Limites de ces mesures

- Le banc 3D est une scène de synthèse, avec un seul scénario de 40 s : il montre qu'un défaut existe et qu'une correction le règle, pas la performance sur de vraies routes.
- Le filtre par le contexte YOLO peut rejeter un vrai panneau situé devant un véhicule détecté.
- Le tuilage a été testé avec le seuil du projet (0,10) sans le réajuster. Le notebook Kaggle choisit un seuil pour chaque variante sur 300 images avant de mesurer sur 500 autres.

## Fichiers

| Fichier | Contenu |
|---|---|
| `m3_v2.py` | Comparaison des variantes de M3 sur le banc 3D (localisation, filtre, temps) |
| `tiling.py` | Test des passes zoomées sur le banc 3D |
| `resultats_banc_3d/` | Tous les CSV de ces deux tests |
| `ADAS_ameliorations_kaggle.ipynb` | Mesure sur de vraies images BDD100K : résolution plus grande et passes zoomées pour les piétons, CNN pour les feux |

Les scripts du banc utilisent les chemins de la machine où ils ont tourné ; adaptez `RUN` (images et vérité terrain du banc) et les chemins des modèles.

## Lancer le notebook Kaggle (environ 20 à 30 minutes, sans réentraîner YOLO)

1. Kaggle › New Notebook › File › Import Notebook : `ADAS_ameliorations_kaggle.ipynb`.
2. Settings : **Accelerator GPU T4**, **Internet On**.
3. Add Input : `solesensei/solesensei_bdd100k`.
4. **Run all**. Les résultats sont dans `/kaggle/working/ameliorations.zip` (CSV + figure + modèle des feux).

Le notebook clone ce dépôt pour prendre YOLO (`models/users_yolo11n.pt`), les fonctions du projet (`projet_cv401.ipynb`) et les listes d'images vues par YOLO, qui sont exclues de la mesure. Il ne réentraîne pas YOLO.
