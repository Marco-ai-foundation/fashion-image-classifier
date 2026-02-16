"""
explore.py - Exploration du dataset Fashion-MNIST
Comprendre les images AVANT de construire le modèle.
"""

import torch
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np
import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIGURES_PATH = os.path.join(PROJECT_ROOT, "reports", "figures")
os.makedirs(FIGURES_PATH, exist_ok=True)

# === NOMS DES CATÉGORIES ===
CLASSES = [
    "T-shirt/Top", "Pantalon", "Pull", "Robe", "Manteau",
    "Sandale", "Chemise", "Basket", "Sac", "Bottine"
]

# === CHARGEMENT DU DATASET ===
print("=" * 60)
print("EXPLORATION — Fashion-MNIST")
print("=" * 60)

# transforms.ToTensor() convertit les images PIL en tenseurs PyTorch
# et normalise les pixels de [0, 255] à [0.0, 1.0]
transform = transforms.ToTensor()

# PyTorch télécharge automatiquement le dataset
train_dataset = torchvision.datasets.FashionMNIST(
    root=os.path.join(PROJECT_ROOT, "data"),
    train=True,         # Données d'entraînement
    download=True,      # Télécharge si pas encore fait
    transform=transform,
)

test_dataset = torchvision.datasets.FashionMNIST(
    root=os.path.join(PROJECT_ROOT, "data"),
    train=False,        # Données de test
    download=True,
    transform=transform,
)

print(f"\nDonnées d'entraînement : {len(train_dataset)} images")
print(f"Données de test        : {len(test_dataset)} images")

# Examiner une image
image, label = train_dataset[0]
print(f"\nForme d'une image : {image.shape}")
print(f"  → {image.shape[0]} canal (niveaux de gris)")
print(f"  → {image.shape[1]}×{image.shape[2]} pixels")
print(f"  → Valeurs : [{image.min():.2f}, {image.max():.2f}]")


# === GRAPHIQUE 1 : Échantillon d'images par catégorie ===
print(f"\n--- Visualisations ---")
print("[1/3] Échantillons par catégorie...")

fig, axes = plt.subplots(2, 5, figsize=(18, 8))
axes = axes.flatten()

for i, classe in enumerate(CLASSES):
    # Trouver la première image de cette classe
    for img, lbl in train_dataset:
        if lbl == i:
            axes[i].imshow(img.squeeze(), cmap="gray")
            axes[i].set_title(classe, fontsize=13, fontweight="bold")
            axes[i].axis("off")
            break

fig.suptitle("Un exemple par catégorie — Fashion-MNIST",
             fontsize=16, fontweight="bold", y=1.02)
plt.tight_layout()
fig.savefig(os.path.join(FIGURES_PATH, "01_echantillons.png"),
            dpi=300, bbox_inches="tight", facecolor="white")
plt.close()
print("  ✅ 01_echantillons.png")


# === GRAPHIQUE 2 : Distribution des classes ===
print("[2/3] Distribution des classes...")

# Compter les images par classe
labels = [label for _, label in train_dataset]
unique, counts = np.unique(labels, return_counts=True)

fig, ax = plt.subplots(figsize=(12, 6))
colors = plt.cm.Set3(np.linspace(0, 1, 10))
bars = ax.bar([CLASSES[i] for i in unique], counts, color=colors, edgecolor="white")

for bar, count in zip(bars, counts):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 50,
            f"{count:,}", ha="center", fontweight="bold", fontsize=10)

ax.set_title("Distribution des catégories (train)\nDataset équilibré = chaque classe a ~6000 images",
             fontsize=14, fontweight="bold")
ax.set_ylabel("Nombre d'images")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
plt.xticks(rotation=30, ha="right")

fig.savefig(os.path.join(FIGURES_PATH, "02_distribution_classes.png"),
            dpi=300, bbox_inches="tight", facecolor="white")
plt.close()
print("  ✅ 02_distribution_classes.png")


# === GRAPHIQUE 3 : Grille 5×5 d'images aléatoires ===
print("[3/3] Grille aléatoire...")

fig, axes = plt.subplots(5, 5, figsize=(12, 12))
indices = np.random.RandomState(42).randint(0, len(train_dataset), 25)

for i, idx in enumerate(indices):
    row, col = divmod(i, 5)
    image, label = train_dataset[idx]
    axes[row][col].imshow(image.squeeze(), cmap="gray")
    axes[row][col].set_title(CLASSES[label], fontsize=10)
    axes[row][col].axis("off")

fig.suptitle("25 images aléatoires du dataset",
             fontsize=16, fontweight="bold", y=1.01)
plt.tight_layout()
fig.savefig(os.path.join(FIGURES_PATH, "03_grille_aleatoire.png"),
            dpi=300, bbox_inches="tight", facecolor="white")
plt.close()
print("  ✅ 03_grille_aleatoire.png")


# === RÉSUMÉ ===
print(f"\n{'='*60}")
print("RÉSUMÉ")
print(f"{'='*60}")
print(f"Train : {len(train_dataset)} images")
print(f"Test  : {len(test_dataset)} images")
print(f"Classes : {len(CLASSES)} catégories")
print(f"Taille image : 28×28 pixels, niveaux de gris")
print(f"Dataset équilibré : ~{counts.mean():.0f} images/classe")
print(f"\n✅ 3 graphiques dans : {FIGURES_PATH}")