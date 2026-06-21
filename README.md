# Deep Learning — Projet de fin de module

Quatre travaux pratiques (TPs) couvrant les principales familles de modèles de deep
learning, de la classification d'images au traitement automatique du langage naturel.

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-TP1%20%7C%20TP2%20%7C%20TP4-ee4c2c)
![TensorFlow](https://img.shields.io/badge/TensorFlow%2FKeras-TP3-ff6f00)
![Colab](https://img.shields.io/badge/Run%20on-Google%20Colab-f9ab00)

---

## Vue d'ensemble

Chaque notebook est un pipeline complet et autonome (chargement des données →
prétraitement → modèle → entraînement → évaluation). Ensemble, ils forment une
progression : **images** (CNN) → **séries temporelles** (LSTM) → **régression
tabulaire** (LSTM) → **langage** (Transformer). Un thème récurrent est le
**transfer learning / fine-tuning** (TP1 et TP4).

| TP | Tâche | Modèle | Jeu de données | Résultat clé |
|----|------|-------|---------|-----------|
| **TP1** | Classification d'images | CNN maison, DenseNet, transfer learning (AlexNet / ResNet18 / VGG16) | FashionMNIST | Exactitude **92,3 %** (CNN), **90,1 %** (ResNet18 fine-tuning progressif) |
| **TP2** | Prévision de séries temporelles | LSTM empilé (3 couches) | UCI Household Electric Power | R² **0,61**, MAE **0,32 kW** |
| **TP3** | Régression (+ TinyML) | LSTM | Vehicle Fuel Consumption | R² **0,95**, MAE **0,41 L/100 km** |
| **TP4** | Classification de texte | DistilBERT (fine-tuning) | emotion (6 classes) | Exactitude **91,9 %**, F1 pondéré **92,0 %** |

---

## Structure du dépôt

```
.
├── tp1_fashionmnist.ipynb     # CNN + DenseNet + transfer learning
├── tp2_lstm.ipynb             # LSTM empilé — consommation électrique
├── tp3_fuel_lstm.ipynb        # Régression LSTM — consommation de carburant (TinyML)
├── tp4_transformers.ipynb     # Fine-tuning DistilBERT — classification d'émotions
└── README.md
```

---

## Les quatre travaux pratiques

### TP1 — FashionMNIST (CNN, DenseNet, Transfer Learning)
Classe 10 catégories de vêtements. Implémente un CNN maison entraîné à partir de zéro,
puis adapte des modèles préentraînés sur ImageNet (DenseNet121, AlexNet, ResNet18,
VGG16) aux images en niveaux de gris 28×28 (conversion en 3 canaux, redimensionnement
en 224×224, normalisation ImageNet, nouvelle tête à 10 classes). Compare les
**stratégies de gel** : extraction de caractéristiques, gel partiel et fine-tuning
progressif.

### TP2 — Consommation électrique (LSTM empilé)
Prévision multivariée à un pas de la puissance active du foyer. Rééchantillonne la série
au pas de la minute vers le pas **horaire**, construit des caractéristiques temporelles
cycliques et entraîne un LSTM empilé à 3 couches. Évalué avec MAE / RMSE / R².

### TP3 — Consommation de carburant des véhicules (LSTM, TinyML)
Prédit la consommation de carburant à partir des attributs du véhicule avec un petit
LSTM (~2 300 paramètres). Comprend une analyse exploratoire (pairplot, corrélation de
Spearman), une analyse des résidus et un **export TinyML** optionnel en code C pour un
déploiement sur microcontrôleur.

### TP4 — Classification d'émotions (Transformers)
Fine-tune **DistilBERT** sur le jeu de données `emotion` (tristesse, joie, amour,
colère, peur, surprise). Illustre le paradigme préentraînement → fine-tuning en TALN,
avec une évaluation exactitude / F1 pondéré et une matrice de confusion.

---

## Exécuter les notebooks

Tous les notebooks sont conçus pour **Google Colab** (ou Kaggle) et installent leurs
propres dépendances dans les premières cellules.

1. Ouvrez un notebook dans Colab.
2. Pour TP1 et TP4, choisissez un runtime GPU : **Runtime → Change runtime type → T4 GPU**.
3. Exécutez toutes les cellules de haut en bas.

| Notebook | GPU | Accès aux données |
|----------|-----|----------------|
| TP1 | Recommandé | Auto (torchvision télécharge FashionMNIST) |
| TP2 | Optionnel | Auto (téléchargement depuis UCI) |
| TP3 | Inutile | **Téléversez `FuelConsumption.csv`** dans le répertoire de travail (Kaggle : `krupadharamshi/fuelconsumption`) |
| TP4 | Recommandé | Auto (Hugging Face `datasets`) |

> Astuce — pour ouvrir directement dans Colab, utilisez :
> `https://colab.research.google.com/github/Badreddiine/DL-tp/blob/main/tp1_fashionmnist.ipynb`.

---

## Stack technique

- **PyTorch** — TP1, TP2, TP4
- **TensorFlow / Keras** — TP3 (conservé en TF pour permettre l'export TinyML)
- **Hugging Face** `transformers` + `datasets` — TP4
- scikit-learn, pandas, matplotlib, seaborn — prétraitement, métriques, visualisation

---

## Remarques

- Le notebook TP4 utilise une fonction `collate_fn` personnalisée plutôt que
  `datasets.set_format("torch")` pour éviter une incompatibilité connue entre `datasets`
  et `torchvision` sur Colab.
- TP2 rééchantillonne au pas horaire et ajuste le scaler uniquement sur la partition
  d'entraînement (pas de fuite de données).
- Le R² élevé de TP3 reflète en grande partie la corrélation d'environ 0,99 entre la
  consommation de carburant et les émissions de CO₂, utilisées en entrée — voir la
  discussion dans le notebook.
