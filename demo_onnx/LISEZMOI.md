# Démo en direct ADAS (sans PyTorch)

Même modèle que le projet (YOLO11n fine-tuné, M4-bis), exporté en ONNX (640 px, NMS inclus) et exécuté par onnxruntime sur le processeur.
Vérifié : 45 boîtes sur 54 identiques au modèle .pt (IoU > 0,9, même classe) ; les écarts sont de petites détections proches du seuil (entrée carrée 640×640 au lieu de rectangulaire).

## Installation (une fois, environ 80 Mo)
```bash
cd demo_onnx
python3 -m venv ~/venv_demo
~/venv_demo/bin/pip install onnxruntime opencv-python "numpy<2"
```

## Lancer
```bash
~/venv_demo/bin/python demo_live.py --source 0                          # webcam
~/venv_demo/bin/python demo_live.py --source exemple_ville_simulee.mp4  # vidéo du banc Gazebo
~/venv_demo/bin/python demo_live.py --source ma_route.mp4               # toute vidéo de route
```
Touches : `q` quitter · `l` lignes (M2) · `f` feux · `v` véhicules · `p` suivi + prédiction à 1 s · `s` capture · `espace` pause.
`--conf 0.10` = seuil du notebook (favorise le rappel) ; 0,25 par défaut, plus calme en direct.

## Ce qui est évalué dans le rapport, et ce qui ne l'est pas
- Piétons / cyclistes (YOLO11n) : évalués (F1 0,654 sur BDD100K).
- Alerte « usager dans la voie » : règle du notebook (Extension 3).
- Lignes M2, couleur des feux (v2), état des feux stop : fonctions copiées du notebook, évaluées dans le notebook.
- Suivi + prédiction à 1 s : filtre de Kalman du notebook (Extension 3), association simplifiée par IoU, sans compensation du mouvement de la caméra ; « ATTENTION » si un piéton est prédit dans la voie.
- Véhicules et feux *détectés* par YOLO : classes du même modèle (BDD100K, 10 classes), **non évaluées** dans le rapport.

## Vidéo de jeu (GTA, etc.)
N'importe quelle vidéo marche : `--source gta.mp4`. Résultat qualitatif seulement (pas de vérité terrain). Citer la source de la vidéo ; dans le dépôt, seuls de courts extraits sont publiés, avec leur source (`videos/LISEZMOI.md`).
