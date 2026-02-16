"""
evaluate.py - Évaluation détaillée du modèle
Matrice de confusion, exemples de prédictions, analyse des erreurs.
"""

import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import os

from src.model import FashionCNN

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_PATH = os.path.join(PROJECT_ROOT, "models")
FIGURES_PATH = os.path.join(PROJECT_ROOT, "reports", "figures")

CLASSES = [
    "T-shirt/Top", "Pantalon", "Pull", "Robe", "Manteau",
    "Sandale", "Chemise", "Basket", "Sac", "Bottine"
]


def evaluer():
    print("=" * 60)
    print("ÉVALUATION DÉTAILLÉE DU CNN")
    print("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Charger le modèle
    model = FashionCNN().to(device)
    model.load_state_dict(torch.load(os.path.join(MODELS_PATH, "best_model.pth"),
                                      map_location=device, weights_only=True))
    model.eval()

    # Charger les données de test
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.2860,), (0.3530,)),
    ])

    test_dataset = torchvision.datasets.FashionMNIST(
        root=os.path.join(PROJECT_ROOT, "data"), train=False, download=True, transform=test_transform
    )
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False, num_workers=0)

    # Prédire sur TOUT le test set
    all_preds = []
    all_labels = []
    all_images = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            outputs = model(images)
            _, predicted = outputs.max(1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_images.extend(images.cpu())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    accuracy = (all_preds == all_labels).mean() * 100
    print(f"\nAccuracy globale : {accuracy:.2f}%")

    # Classification report
    print(f"\n--- Rapport de classification ---")
    print(classification_report(all_labels, all_preds, target_names=CLASSES))

    # === GRAPHIQUE 1 : Matrice de confusion ===
    print("--- Visualisations ---")
    print("[1/3] Matrice de confusion...")

    cm = confusion_matrix(all_labels, all_preds)

    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=CLASSES, yticklabels=CLASSES, ax=ax)
    ax.set_title(f"Matrice de confusion — Accuracy : {accuracy:.2f}%",
                 fontsize=14, fontweight="bold")
    ax.set_xlabel("Prédit", fontsize=12)
    ax.set_ylabel("Réel", fontsize=12)
    plt.xticks(rotation=30, ha="right")
    plt.yticks(rotation=0)

    fig.savefig(os.path.join(FIGURES_PATH, "05_matrice_confusion.png"),
                dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print("  ✅ 05_matrice_confusion.png")

    # === GRAPHIQUE 2 : Accuracy par classe ===
    print("[2/3] Accuracy par classe...")

    class_acc = cm.diagonal() / cm.sum(axis=1) * 100

    fig, ax = plt.subplots(figsize=(12, 6))
    colors = ["#10B981" if a >= 90 else "#F59E0B" if a >= 80 else "#EF4444" for a in class_acc]
    bars = ax.bar(CLASSES, class_acc, color=colors, edgecolor="white")

    for bar, acc in zip(bars, class_acc):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f"{acc:.1f}%", ha="center", fontweight="bold", fontsize=10)

    ax.set_title("Accuracy par catégorie\n🟢 >90%  🟡 80-90%  🔴 <80%",
                 fontsize=14, fontweight="bold")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 105)
    ax.axhline(y=90, color="#10B981", linestyle="--", alpha=0.5, label="Seuil 90%")
    ax.legend()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.xticks(rotation=30, ha="right")

    fig.savefig(os.path.join(FIGURES_PATH, "06_accuracy_par_classe.png"),
                dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print("  ✅ 06_accuracy_par_classe.png")

    # === GRAPHIQUE 3 : Exemples de prédictions ===
    print("[3/3] Exemples de prédictions...")

    # Dé-normaliser pour afficher
    mean, std = 0.2860, 0.3530

    fig, axes = plt.subplots(3, 6, figsize=(18, 10))

    # Ligne 1 : Bonnes prédictions
    correct_idx = np.where(all_preds == all_labels)[0]
    for i in range(6):
        idx = correct_idx[np.random.RandomState(42+i).randint(0, len(correct_idx))]
        img = all_images[idx].squeeze() * std + mean
        axes[0][i].imshow(img, cmap="gray")
        axes[0][i].set_title(f"✅ {CLASSES[all_preds[idx]]}", fontsize=9, color="green")
        axes[0][i].axis("off")
    axes[0][0].set_ylabel("CORRECT", fontsize=12, fontweight="bold", color="green")

    # Ligne 2 : Mauvaises prédictions
    wrong_idx = np.where(all_preds != all_labels)[0]
    for i in range(6):
        idx = wrong_idx[np.random.RandomState(42+i).randint(0, len(wrong_idx))]
        img = all_images[idx].squeeze() * std + mean
        axes[1][i].imshow(img, cmap="gray")
        axes[1][i].set_title(f"❌ Prédit: {CLASSES[all_preds[idx]]}\nRéel: {CLASSES[all_labels[idx]]}",
                             fontsize=8, color="red")
        axes[1][i].axis("off")
    axes[1][0].set_ylabel("ERREURS", fontsize=12, fontweight="bold", color="red")

    # Ligne 3 : Confusions fréquentes (Chemise vs T-shirt)
    confused_idx = np.where((all_labels == 6) & (all_preds == 0))[0]  # Chemise prédite T-shirt
    if len(confused_idx) >= 6:
        sample = confused_idx[:6]
    else:
        sample = wrong_idx[:6]
    for i, idx in enumerate(sample):
        img = all_images[idx].squeeze() * std + mean
        axes[2][i].imshow(img, cmap="gray")
        axes[2][i].set_title(f"Prédit: {CLASSES[all_preds[idx]]}\nRéel: {CLASSES[all_labels[idx]]}",
                             fontsize=8, color="orange")
        axes[2][i].axis("off")
    axes[2][0].set_ylabel("CONFUSIONS\nFRÉQUENTES", fontsize=10, fontweight="bold", color="orange")

    fig.suptitle(f"Exemples de prédictions — {accuracy:.1f}% accuracy globale",
                 fontsize=16, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(os.path.join(FIGURES_PATH, "07_exemples_predictions.png"),
                dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print("  ✅ 07_exemples_predictions.png")

    # === RÉSUMÉ ===
    print(f"\n{'='*60}")
    print("RÉSUMÉ")
    print(f"{'='*60}")
    print(f"Accuracy globale : {accuracy:.2f}%")
    print(f"Meilleure classe : {CLASSES[class_acc.argmax()]} ({class_acc.max():.1f}%)")
    print(f"Pire classe      : {CLASSES[class_acc.argmin()]} ({class_acc.min():.1f}%)")
    print(f"Erreurs totales  : {len(wrong_idx)} / {len(all_labels)}")


if __name__ == "__main__":
    evaluer()