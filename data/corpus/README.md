# Inspection de bouteilles en temps réel (YOLO26n-seg + interface web)

## Résultat fourni par image
| champ | contenu |
|---|---|
| `status` | `defective` ou `not_defective` (vide si aucune bouteille n'est vue) |
| `anomaly_score` | 0 à 1 : plus forte confiance d'un défaut détecté (ce n'est pas une probabilité calibrée) |
| `defect_type` | `broken_large`, `broken_small`, `contamination` (vide si conforme) |
| `mask` | masque de segmentation (PNG) |
| `image` | image originale avec masque superposé (JPEG) |
| `explanation` | texte : quoi, où, quelle surface, que faire (phrases construites à partir de la détection) |

## Jeu de données : MVTec AD, catégorie « bottle »
- Téléchargement : https://www.mvtec.com/company/research/datasets/mvtec-ad (`bottle.tar.xz`)
- Licence CC BY-NC-SA 4.0 : **usage non commercial uniquement**
- Photos de **l'ouverture vue de dessus**, sur fond clair. Un modèle entraîné dessus ne fonctionnera
  pas sur des bouteilles filmées de côté, et ne connaît ni bouchon, ni étiquette, ni niveau.
- Il y a peu d'images défectueuses (une soixantaine) : les résultats sont à interpréter avec prudence.

## Entraînement (Google Colab conseillé : ouvrez `entrainement_colab.ipynb`)
```bash
pip install -r requirements.txt
tar -xf bottle.tar.xz
python scripts/prepare_dataset.py --mvtec bottle
python scripts/train.py --epochs 100
python scripts/evaluate.py
```

## Lancer l'application
```bash
python app/server.py --model models/defauts.pt
```
Ouvrez http://localhost:8000 puis importez une vidéo, une image, ou activez la caméra.
La vidéo est lue normalement et les images sont analysées aussi vite que la machine le permet :
sans carte graphique, certaines images sont sautées. Ralentissez la ligne ou utilisez un GPU
si une bouteille n'est pas vue au moins deux fois.

Vidéo d'essai à partir des images de test : `python scripts/make_video.py` (crée `data/demo.webm`). Le navigateur lit le MP4 (H.264) et le WebM ; un AVI ou MP4 « mp4v » doit être converti.

## Essai sans le vrai jeu de données
```bash
python scripts/make_synthetic.py
python scripts/prepare_dataset.py --mvtec data/synthetique/bottle --repeat 1
python scripts/train.py --epochs 25 --imgsz 320
python app/server.py --imgsz 320
```
Ces images sont **dessinées** : elles vérifient le logiciel, pas sa précision réelle.

## Licence du modèle
Ultralytics YOLO est sous AGPL-3.0.

## Autre jeu : vraies photos (écrasée, bouchon, étiquette)
https://universe.roboflow.com/final-project-e2pr3/product-defect-detection-i79dc (CC BY 4.0)

Téléchargez l'export **YOLOv8**, décompressez-le dans `data/roboflow/`, puis :
```bash
python scripts/train_roboflow.py --data data/roboflow/data.yaml
python app/server.py
```
Défauts signalés : `crumbled`, `no-cap`, `no-label` (déduit quand aucune étiquette n'est vue sur
une bouteille entière). Le modèle détecte des rectangles : le masque est un rectangle, pas un contour.
`scripts/evaluate.py` concerne uniquement le jeu MVTec.
