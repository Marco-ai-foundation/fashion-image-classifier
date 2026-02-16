"""
train.py - Entraînement du CNN sur Fashion-MNIST
La boucle d'entraînement est le cœur du Deep Learning.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
import time
import os

from src.model import FashionCNN, compter_parametres

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_PATH = os.path.join(PROJECT_ROOT, "models")
FIGURES_PATH = os.path.join(PROJECT_ROOT, "reports", "figures")
os.makedirs(MODELS_PATH, exist_ok=True)
os.makedirs(FIGURES_PATH, exist_ok=True)

BLEU = "#2563EB"
ROUGE = "#EF4444"
VERT = "#10B981"

CLASSES = [
    "T-shirt/Top", "Pantalon", "Pull", "Robe", "Manteau",
    "Sandale", "Chemise", "Basket", "Sac", "Bottine"
]


def entrainer():
    print("=" * 60)
    print("ENTRAÎNEMENT DU CNN — Fashion-MNIST")
    print("=" * 60)

    # === DEVICE ===
    # Si tu as un GPU NVIDIA, PyTorch l'utilise automatiquement
    # Sinon, CPU — plus lent mais fonctionne
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n🖥️  Device : {device}")

    # === DATA AUGMENTATION ===
    # On transforme légèrement les images pour que le modèle soit plus robuste
    # C'est comme montrer le même objet sous différents angles
    train_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(),           # Miroir horizontal (50% chance)
        transforms.RandomRotation(10),               # Rotation ±10°
        transforms.ToTensor(),                       # Convertir en tenseur
        transforms.Normalize((0.2860,), (0.3530,)),  # Normaliser (moyenne, écart-type de FashionMNIST)
    ])

    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.2860,), (0.3530,)),
    ])

    # === CHARGEMENT ===
    train_dataset = torchvision.datasets.FashionMNIST(
        root=os.path.join(PROJECT_ROOT, "data"), train=True, download=True, transform=train_transform
    )
    test_dataset = torchvision.datasets.FashionMNIST(
        root=os.path.join(PROJECT_ROOT, "data"), train=False, download=True, transform=test_transform
    )

    # DataLoader : distribue les données en batches
    # shuffle=True mélange les données à chaque epoch (évite que le modèle
    # apprenne l'ORDRE des données au lieu des PATTERNS)
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False, num_workers=0)

    print(f"Train : {len(train_dataset)} images → {len(train_loader)} batches de 64")
    print(f"Test  : {len(test_dataset)} images → {len(test_loader)} batches de 64")

    # === MODÈLE ===
    model = FashionCNN().to(device)
    print(f"\nModèle : {compter_parametres(model):,} paramètres")

    # === LOSS & OPTIMIZER ===
    # CrossEntropyLoss = la loss standard pour la classification
    # Adam = optimizer le plus populaire (adapte le learning rate automatiquement)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # Scheduler : réduit le learning rate quand le modèle stagne
    # Comme un élève qui ralentit pour peaufiner les détails
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)

    # === BOUCLE D'ENTRAÎNEMENT ===
    num_epochs = 15
    historique = {"train_loss": [], "train_acc": [], "test_loss": [], "test_acc": []}
    meilleur_acc = 0

    print(f"\n{'─'*60}")
    print(f"{'Epoch':<8} {'Train Loss':<13} {'Train Acc':<12} {'Test Loss':<12} {'Test Acc':<12} {'Temps':<8}")
    print(f"{'─'*60}")

    for epoch in range(num_epochs):
        debut_epoch = time.time()

        # --- PHASE D'ENTRAÎNEMENT ---
        model.train()  # Active le dropout et la batch norm en mode train
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            # 1. Remettre les gradients à zéro
            optimizer.zero_grad()

            # 2. Forward : passer les images dans le modèle
            outputs = model(images)

            # 3. Calculer la loss (erreur)
            loss = criterion(outputs, labels)

            # 4. Backward : calculer les gradients (comment ajuster les poids)
            loss.backward()

            # 5. Optimizer : ajuster les poids
            optimizer.step()

            train_loss += loss.item()
            _, predicted = outputs.max(1)
            train_total += labels.size(0)
            train_correct += predicted.eq(labels).sum().item()

        train_loss /= len(train_loader)
        train_acc = 100.0 * train_correct / train_total

        # --- PHASE DE TEST ---
        model.eval()  # Désactive le dropout (on veut la vraie performance)
        test_loss = 0.0
        test_correct = 0
        test_total = 0

        with torch.no_grad():  # Pas besoin de gradients pour le test
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)

                test_loss += loss.item()
                _, predicted = outputs.max(1)
                test_total += labels.size(0)
                test_correct += predicted.eq(labels).sum().item()

        test_loss /= len(test_loader)
        test_acc = 100.0 * test_correct / test_total

        # Scheduler
        scheduler.step(test_loss)

        # Historique
        historique["train_loss"].append(train_loss)
        historique["train_acc"].append(train_acc)
        historique["test_loss"].append(test_loss)
        historique["test_acc"].append(test_acc)

        duree = time.time() - debut_epoch

        # Sauvegarder le meilleur modèle
        star = ""
        if test_acc > meilleur_acc:
            meilleur_acc = test_acc
            torch.save(model.state_dict(), os.path.join(MODELS_PATH, "best_model.pth"))
            star = " ⭐"

        print(f"{epoch+1:<8} {train_loss:<13.4f} {train_acc:<12.2f} {test_loss:<12.4f} {test_acc:<12.2f} {duree:<8.1f}{star}")

    # === RÉSULTAT FINAL ===
    print(f"\n{'='*60}")
    print(f"🏆 MEILLEURE ACCURACY TEST : {meilleur_acc:.2f}%")
    print(f"{'='*60}")
    print(f"✅ Modèle sauvegardé : {MODELS_PATH}/best_model.pth")

    # === GRAPHIQUES ===
    print("\n--- Graphiques ---")

    # Courbes d'apprentissage
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    epochs = range(1, num_epochs + 1)

    axes[0].plot(epochs, historique["train_loss"], color=BLEU, label="Train", linewidth=2)
    axes[0].plot(epochs, historique["test_loss"], color=ROUGE, label="Test", linewidth=2)
    axes[0].set_title("Loss (erreur) par epoch", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, historique["train_acc"], color=BLEU, label="Train", linewidth=2)
    axes[1].plot(epochs, historique["test_acc"], color=ROUGE, label="Test", linewidth=2)
    axes[1].set_title("Accuracy (%) par epoch", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.suptitle(f"Courbes d'apprentissage — Accuracy finale : {meilleur_acc:.2f}%",
                 fontsize=16, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(os.path.join(FIGURES_PATH, "04_courbes_apprentissage.png"),
                dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print("  ✅ 04_courbes_apprentissage.png")

    return model, historique, meilleur_acc


if __name__ == "__main__":
    entrainer()