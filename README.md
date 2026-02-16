# 👗 Classification d'Images de Vêtements — Deep Learning (CNN)

> Réseau de neurones convolutif (CNN) qui classifie automatiquement des images
> de vêtements en 10 catégories avec ~92% d'accuracy, déployé via Streamlit.

![Python](https://img.shields.io/badge/Python-3.14-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep_Learning-red)
![CNN](https://img.shields.io/badge/CNN-Computer_Vision-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-Interface-green)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen)

---

## 🎯 Contexte métier

**Scénario** : Data Scientist dans une entreprise e-commerce. Des milliers de photos
de produits arrivent chaque jour et doivent être classifiées automatiquement pour
alimenter le catalogue (T-shirt, pantalon, sac, chaussure, etc.).

**Solution** : Un CNN entraîné sur 70 000 images qui classifie en temps réel
un vêtement parmi 10 catégories.

## 📊 Résultats

| Métrique | Valeur |
|----------|--------|
| **Accuracy globale** | ~92% |
| **Paramètres du modèle** | 422 474 |
| **Temps d'entraînement** | ~20 min (CPU) |
| **Dataset** | 70 000 images (60k train + 10k test) |
| **Catégories** | 10 classes équilibrées |

### Les 10 catégories

| Label | Catégorie | Label | Catégorie |
|-------|-----------|-------|-----------|
| 0 | 👕 T-shirt/Top | 5 | 🩴 Sandale |
| 1 | 👖 Pantalon | 6 | 👔 Chemise |
| 2 | 🧶 Pull | 7 | 👟 Basket |
| 3 | 👗 Robe | 8 | 👜 Sac |
| 4 | 🧥 Manteau | 9 | 👢 Bottine |

## 🖼️ Visualisations

### Exploration du dataset
![Échantillons](reports/figures/01_echantillons.png)
![Distribution](reports/figures/02_distribution_classes.png)

### Entraînement
![Courbes d'apprentissage](reports/figures/04_courbes_apprentissage.png)

### Évaluation
![Matrice de confusion](reports/figures/05_matrice_confusion.png)
![Accuracy par classe](reports/figures/06_accuracy_par_classe.png)
![Exemples de prédictions](reports/figures/07_exemples_predictions.png)

## 🧠 Architecture du CNN

```
Image (1, 28, 28)
       ↓
Conv1 (32 filtres) → BatchNorm → ReLU → MaxPool
       ↓  (32, 14, 14)
Conv2 (64 filtres) → BatchNorm → ReLU → MaxPool
       ↓  (64, 7, 7)
Conv3 (128 filtres) → BatchNorm → ReLU → MaxPool
       ↓  (128, 3, 3)
Flatten → 1 152 valeurs
       ↓
FC1 (256) → ReLU → Dropout(0.5)
       ↓
FC2 (128) → ReLU → Dropout(0.3)
       ↓
FC3 (10) → 10 catégories
```

### Techniques utilisées

| Technique | Rôle |
|-----------|------|
| **BatchNorm** | Stabilise et accélère l'apprentissage |
| **Dropout (0.3-0.5)** | Réduit l'overfitting |
| **Data Augmentation** | Rotation ±10°, flip horizontal |
| **Adam optimizer** | Adapte le learning rate par paramètre |
| **ReduceLROnPlateau** | Réduit le LR quand le modèle stagne |

## 🚀 Installation & Utilisation

```bash
git clone https://github.com/Marco-ai-foundation/fashion-image-classifier.git
cd fashion-image-classifier
pip install -r requirements.txt

# Explorer les données
python -m src.explore

# Entraîner le modèle (~20 min sur CPU)
python -m src.train

# Évaluer en détail
python -m src.evaluate

# Interface Streamlit
streamlit run app_streamlit.py
```

## 🛠️ Stack technique

- **Deep Learning** : PyTorch (CNN, DataLoader, transforms)
- **Data** : torchvision (Fashion-MNIST)
- **Visualisation** : Matplotlib, Seaborn
- **Évaluation** : Scikit-learn (confusion matrix, classification report)
- **Interface** : Streamlit
- **Techniques ML** : Data Augmentation, BatchNorm, Dropout, LR Scheduling

## 📁 Structure du projet

```
fashion-image-classifier/
├── src/
│   ├── explore.py          # Exploration du dataset (3 graphiques)
│   ├── model.py            # Architecture CNN (FashionCNN)
│   ├── train.py            # Boucle d'entraînement (15 epochs)
│   └── evaluate.py         # Évaluation détaillée (confusion matrix)
├── models/
│   └── best_model.pth      # Meilleur modèle sauvegardé
├── reports/figures/         # 7 graphiques générés
├── app_streamlit.py        # Interface interactive
├── data/                   # Dataset (auto-téléchargé)
└── README.md
```

## 📚 Ce que j'ai appris

- **Deep Learning** : architecture CNN, couches convolutives, pooling, fully connected
- **PyTorch** : tenseurs, autograd, DataLoader, transforms, model.train()/eval()
- **Boucle d'entraînement** : forward → loss → backward → optimizer
- **Régularisation** : Dropout, BatchNorm, Data Augmentation
- **Évaluation** : matrice de confusion, accuracy par classe, analyse d'erreurs
- **Computer Vision** : comment un CNN "voit" une image (bords → formes → objets)
- **Passage ML → DL** : de scikit-learn (données tabulaires) à PyTorch (images)

## 🔮 Améliorations possibles

- [ ] Transfer Learning avec ResNet18 pré-entraîné
- [ ] Images en couleur (3 canaux RGB)
- [ ] Déploiement API FastAPI pour inférence
- [ ] Grad-CAM pour visualiser ce que le CNN "regarde"
- [ ] Entraînement sur GPU (CUDA) pour accélérer
- [ ] Test sur des images réelles (hors dataset)

## 👤 Auteur

**Marco** — Étudiant en ingénierie informatique (ESIEA), spécialisation IA & Data Science.
En recherche d'alternance Data Analyst / Data Scientist.


ATTENTION ! le modèle a appris des patterns spécifiques au dataset (silhouettes 28×28 en niveaux de gris) qui n'existent pas dans des photos réelles. La solution serait d'utiliser le Transfer Learning avec un modèle pré-entraîné sur ImageNet comme ResNet, qui a déjà appris des features visuelles universelles.

La vraie solution en production
En entreprise, on ne construit jamais un CNN from scratch sur 28×28 pixels. On utilise le Transfer Learning :
ResNet18 (pré-entraîné sur 14 millions d'images réelles)
    
→ On remplace la dernière couche par nos 10 catégories
→ On fine-tune sur nos propres images en haute résolution
→ Résultat : +95% accuracy sur de vraies photos

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-blue)](https://www.linkedin.com/in/marc-olivier-rhamdi-emaleu-kakanou-44a954301/)
[![GitHub](https://img.shields.io/badge/GitHub-Follow-black)](https://github.com/Marco-ai-foundation)