# Améliorations après la soutenance

Trois faiblesses relevées pendant la soutenance ont été reprises : la localisation des panneaux (M3), les piétons lointains et la lecture des feux. Chaque changement est **mesuré** avant d'être gardé, et les résultats négatifs sont conservés.

| Faiblesse | Changement | Où c'est mesuré | Résultat | Statut |
|---|---|---|---|---|
| M3 ne localise pas les petits panneaux | Suppression de l'ouverture 5 × 5 qui effaçait l'anneau rouge fin | Ville simulée (Gazebo), 86 panneaux avec position exacte | Panneaux de 25 px et plus : **0 % → 93,3 %** trouvés et bien lus ; 15–25 px : 0 % → 30,8 % | Gardé |
| M3 voit des panneaux sur les piétons, les véhicules et les feux | Un candidat dont le centre est dans une boîte YOLO (personne, véhicule, feu, conf ≥ 0,3) est rejeté | Même banc, 201 images | Faux panneaux : 23 (notebook) → 34 (sans ouverture) → **3** (avec le filtre) | Gardé |
| M3 est lent (104 ms dans le pipeline) | Appel direct du CNN au lieu de `model.predict()` de Keras | Même banc, CPU, images avec candidats | Classement des vignettes : **63 → 22 ms** (médiane) | Gardé |
| Feux (67,9 % avec des règles HSV) | Petit CNN appris sur la moitié A des feux | BDD100K, moitié B (2 383 feux) | **67,9 % → 79,6 %** ; écart +11,9 points [+9,2 ; +14,3] ; F1 macro 0,593 → 0,666 | Gardé |
| Piétons lointains (70,4 % sur le test) | Image entière à 1 600 ou 1 920 px, passes zoomées, tuiles | BDD100K, 500 images jamais vues | 1 920 px : lointains **+4,8 points** [+2,1 ; +7,5] mais F1 −2,4 points [−3,8 ; −1,1] ; les autres variantes ne font pas mieux | Non retenu |
| Piétons lointains | Passes zoomées (horizon ou tuiles) | Ville simulée | **Négatif** : précision 0,626 → 0,436 / 0,363, rappel sans gain | Non retenu |

Avec la version corrigée de M3, la limitation de vitesse (ISA) passe à 50 à t = 2,2 s puis à 30 à t = 23,2 s sur le banc ; avec la version du notebook, aucun panneau n'était lu.

## Résultats sur BDD100K (Google Colab, `resultats_bdd100k/`)

**Feux tricolores** (moitié B, 2 383 feux jamais utilisés pour apprendre ni pour régler) :

| Méthode | Accuracy [IC 95 %] | F1 macro | Rappel rouge | orange | vert | éteint |
|---|---|---|---|---|---|---|
| Règles HSV v2 (projet) | 67,9 % [65,1 ; 70,2] | 0,593 | 67,6 % | 71,2 % | 70,0 % | 65,4 % |
| CNN appris | **79,6 %** [77,7 ; 81,5] | **0,666** | 63,3 % | 53,8 % | 86,1 % | 84,1 % |

L'écart, +11,9 points [+9,2 ; +14,3], est prouvé. Limite : le CNN lit moins bien l'orange (53,8 %) et un peu moins bien le rouge ; l'orange est la classe la plus rare.

**Piétons** (500 images du split officiel *val*, jamais vues par YOLO ; le seuil de chaque variante est choisi sur 300 autres images) :

| Variante | Seuil | F1 [IC 95 %] | Rappel éloignés | Écart F1 / base | Écart éloignés / base |
|---|---|---|---|---|---|
| base (1 280 px) | 0,15 | 0,710 [0,692 ; 0,728] | 63,3 % | — | — |
| 1 600 px | 0,15 | 0,705 | 65,6 % | −0,005 [−0,017 ; +0,008] | +2,2 points [−0,1 ; +4,6] |
| 1 920 px | 0,15 | 0,686 | 68,2 % | **−0,024** [−0,038 ; −0,011] | **+4,8 points** [+2,1 ; +7,5] |
| + zoom | 0,20 | 0,679 | 63,6 % | −0,030 [−0,042 ; −0,020] | +0,3 point [−1,9 ; +2,4] |
| + tuiles | 0,25 | 0,680 | 67,1 % | −0,030 [−0,042 ; −0,018] | +3,8 points [+1,5 ; +6,3] |

Lecture : agrandir l'image à 1 920 px fait trouver nettement plus de piétons lointains, mais ajoute des fausses alertes, si bien que le F1 baisse ; le temps est multiplié par environ 2,4. Selon notre règle (coût 5 × manqués + fausses alertes, sur les images de choix), la base reste la meilleure (coût 1 661, contre 1 673 à 1 746 pour les autres variantes) : elle est donc gardée. 1 920 px reste une option si l'on privilégie les piétons lointains.

À 1 600 px, le gain sur les piétons lointains (+2,2 points [−0,1 ; +4,6]) n'est pas prouvé : l'intervalle contient 0. Le zoom sur l'horizon ne change rien (+0,3 point [−1,9 ; +2,4]).

Ces chiffres ne se comparent qu'entre eux : les images (split officiel *val*) et le seuil (0,15, choisi ici) diffèrent du test principal du projet (F1 0,654). Les temps ont été mesurés sur le processeur de Colab, pas sur GPU.

## Une correction

Notre présentation expliquait la lenteur de M3 par le fait qu’il « classe les panneaux un par un ». C'est faux : `detect_signs` (cellule 30 du notebook) classe déjà toutes les vignettes d'une image en un seul lot. Le coût vient surtout de `model.predict()`, qui a un coût fixe à chaque appel même pour quelques vignettes. Un appel direct `model(x, training=False)` le réduit d'environ trois fois.

## Limites de ces mesures

- Le banc 3D est une scène de synthèse, avec un seul scénario de 40 s : il montre qu'un défaut existe et qu'une correction le règle, pas la performance sur de vraies routes.
- Le filtre par le contexte YOLO peut rejeter un vrai panneau situé devant un véhicule détecté.
- Sur le banc, le tuilage a été testé avec le seuil du projet (0,10) sans le réajuster ; sur BDD100K, chaque variante a son propre seuil.

## Fichiers

| Fichier | Contenu |
|---|---|
| `m3_v2.py` | Comparaison des variantes de M3 sur le banc 3D (localisation, filtre, temps) |
| `tiling.py` | Test des passes zoomées sur le banc 3D |
| `resultats_banc_3d/` | Tous les CSV de ces deux tests |
| `ADAS_ameliorations_kaggle.ipynb` | Mesure sur de vraies images BDD100K : résolution plus grande et passes zoomées pour les piétons, CNN pour les feux |
| `resultats_bdd100k/` | Ses résultats (exécuté sur Google Colab) : CSV et figure ; le modèle des feux est dans `models/feux_cnn.keras` |

Les scripts du banc utilisent les chemins de la machine où ils ont tourné ; adaptez `RUN` (images et vérité terrain du banc) et les chemins des modèles.

## Relancer la mesure (Kaggle ou Colab, sans réentraîner YOLO)

1. Kaggle › New Notebook › File › Import Notebook : `ADAS_ameliorations_kaggle.ipynb`.
2. Settings : **Accelerator GPU T4**, **Internet On**.
3. Add Input : `solesensei/solesensei_bdd100k`.
4. **Run all**. Les résultats sont dans `/kaggle/working/ameliorations.zip` (CSV + figure + modèle des feux). Compter environ 30 min sur GPU, plusieurs heures sur processeur.

Sur Google Colab : ajouter en tête une cellule qui télécharge `solesensei/solesensei_bdd100k` avec `kagglehub` (environ 7,6 Go) et définit `ADAS_INPUT` (dossier du dataset) et `ADAS_WORK=/content`.

Le notebook clone ce dépôt pour prendre YOLO (`models/users_yolo11n.pt`), les fonctions du projet (`projet_cv401.ipynb`) et les listes d'images vues par YOLO, qui sont exclues de la mesure. Il ne réentraîne pas YOLO.
