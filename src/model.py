"""
model.py - Architecture du CNN (Convolutional Neural Network)
Définit la structure du réseau de neurones.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FashionCNN(nn.Module):
    """
    Réseau de neurones convolutif pour classifier des images 28×28.

    Architecture :

    Image (1, 28, 28)
         ↓
    Conv1 (32 filtres, 3×3) → ReLU → MaxPool (2×2)
         ↓ sortie : (32, 13, 13)
    Conv2 (64 filtres, 3×3) → ReLU → MaxPool (2×2)
         ↓ sortie : (64, 5, 5)
    Conv3 (128 filtres, 3×3) → ReLU → MaxPool (2×2)
         ↓ sortie : (128, 1, 1)
    Flatten → 128 valeurs
         ↓
    FC1 (128 → 256) → ReLU → Dropout(0.5)
         ↓
    FC2 (256 → 128) → ReLU → Dropout(0.3)
         ↓
    FC3 (128 → 10) → les 10 catégories

    nn.Module est la classe de base pour tous les modèles PyTorch.
    Comme Base dans SQLAlchemy — tout modèle en hérite.
    """

    def __init__(self):
        super(FashionCNN, self).__init__()

        # === COUCHES CONVOLUTIVES ===
        # Conv2d(entrée, sortie, taille_filtre)
        # Le filtre "glisse" sur l'image et détecte des patterns

        # Couche 1 : 1 canal (gris) → 32 filtres
        # Chaque filtre apprend à détecter un pattern différent
        # (bord horizontal, bord vertical, courbe, etc.)
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)  # Normalisation pour stabiliser l'apprentissage

        # Couche 2 : 32 → 64 filtres (détecte des patterns plus complexes)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)

        # Couche 3 : 64 → 128 filtres (détecte des formes d'objets)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)

        # MaxPool réduit la taille de l'image par 2
        # 28→14→7→3 (puis 3→1 avec la dernière couche)
        self.pool = nn.MaxPool2d(2, 2)

        # === COUCHES FULLY CONNECTED ===
        # Après les convolutions, on "aplatit" et on classifie
        self.fc1 = nn.Linear(128 * 3 * 3, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, 10)  # 10 classes de sortie

        # Dropout : "éteint" aléatoirement des neurones pendant l'entraînement
        # Force le réseau à ne pas dépendre d'un seul chemin → réduit l'overfitting
        # C'est comme étudier sans ses notes : ça force à vraiment comprendre
        self.dropout1 = nn.Dropout(0.5)
        self.dropout2 = nn.Dropout(0.3)

    def forward(self, x):
        """
        Définit comment les données traversent le réseau.
        PyTorch appelle cette méthode automatiquement.

        x shape : (batch_size, 1, 28, 28)
        """
        # Bloc conv 1 : Conv → BatchNorm → ReLU → Pool
        x = self.pool(F.relu(self.bn1(self.conv1(x))))  # → (batch, 32, 14, 14)

        # Bloc conv 2
        x = self.pool(F.relu(self.bn2(self.conv2(x))))  # → (batch, 64, 7, 7)

        # Bloc conv 3
        x = self.pool(F.relu(self.bn3(self.conv3(x))))  # → (batch, 128, 3, 3)

        # Aplatir : (batch, 128, 3, 3) → (batch, 1152)
        x = x.view(x.size(0), -1)

        # Couches fully connected
        x = self.dropout1(F.relu(self.fc1(x)))  # → (batch, 256)
        x = self.dropout2(F.relu(self.fc2(x)))  # → (batch, 128)
        x = self.fc3(x)  # → (batch, 10)

        return x


def compter_parametres(model):
    """Compte le nombre de paramètres entraînables."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    model = FashionCNN()
    print(model)
    print(f"\nNombre de paramètres : {compter_parametres(model):,}")

    # Test avec une image fictive
    x = torch.randn(1, 1, 28, 28)  # 1 image, 1 canal, 28×28
    output = model(x)
    print(f"Sortie : {output.shape}")  # Doit être (1, 10) → 10 probabilités