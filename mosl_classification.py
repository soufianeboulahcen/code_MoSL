"""
Moroccan Sign Language (MoSL) Classification
CNN-based video classification using PyTorch (CPU only)
"""

import os
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────
DATASET_PATH = "/kaggle/input/datasets/soufianebou/dataset-sign-language/vedios-dataset"
CATEGORIES   = ["Diverse", "Numbers", "Letters"]
FRAMES_PER_VIDEO = 10
IMG_SIZE         = 64
BATCH_SIZE       = 16
EPOCHS           = 30
LEARNING_RATE    = 1e-3
TEST_SIZE        = 0.2
RANDOM_SEED      = 42
MODEL_SAVE_PATH  = "mosl_cnn_model.pth"

torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
DEVICE = torch.device("cpu")
print(f"Device: {DEVICE}")


# ─────────────────────────────────────────────
# 1. EXTRACTION DES FRAMES
# ─────────────────────────────────────────────
def extract_frames(video_path, num_frames=FRAMES_PER_VIDEO, img_size=IMG_SIZE):
    """
    Extrait `num_frames` frames uniformément réparties dans la vidéo.
    Retourne un tableau numpy de forme (num_frames, img_size, img_size, 3).
    """
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames == 0:
        cap.release()
        return None

    # Indices uniformément espacés
    indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
    frames = []

    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            # Si la frame est manquante, on duplique la dernière valide
            frame = frames[-1] if frames else np.zeros((img_size, img_size, 3), dtype=np.uint8)
        else:
            frame = cv2.resize(frame, (img_size, img_size))
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame)

    cap.release()

    if len(frames) < num_frames:
        # Compléter si nécessaire
        while len(frames) < num_frames:
            frames.append(frames[-1])

    return np.array(frames, dtype=np.float32)


# ─────────────────────────────────────────────
# 2. CHARGEMENT DU DATASET
# ─────────────────────────────────────────────
def load_dataset(dataset_path, categories):
    """
    Parcourt les dossiers de catégories, extrait les frames de chaque vidéo.
    Retourne X (données) et y (labels).
    """
    X, y = [], []
    label_map = {cat: idx for idx, cat in enumerate(categories)}

    for category in categories:
        folder = os.path.join(dataset_path, category)
        if not os.path.exists(folder):
            print(f"[AVERTISSEMENT] Dossier introuvable: {folder}")
            continue

        video_files = [
            f for f in os.listdir(folder)
            if f.lower().endswith((".mp4", ".avi", ".mov", ".mkv"))
        ]

        print(f"\nChargement de '{category}' ({len(video_files)} vidéos)...")

        for video_file in tqdm(video_files, desc=category):
            video_path = os.path.join(folder, video_file)
            frames = extract_frames(video_path)

            if frames is None:
                continue

            X.append(frames)
            y.append(label_map[category])

    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int64)


# ─────────────────────────────────────────────
# 3. DATASET PYTORCH
# ─────────────────────────────────────────────
class SignLanguageDataset(Dataset):
    """
    Dataset PyTorch pour les vidéos de langue des signes.
    Chaque échantillon est une séquence de frames aplaties en un tenseur 2D
    de forme (frames * channels, height, width) pour le CNN.
    """

    def __init__(self, X, y, transform=None):
        # X: (N, frames, H, W, C) → normalisation [0, 1]
        self.X = torch.tensor(X / 255.0, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)
        self.transform = transform

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        # Forme: (frames, H, W, C) → (frames*C, H, W) pour le CNN
        frames = self.X[idx]                        # (10, 64, 64, 3)
        frames = frames.permute(0, 3, 1, 2)         # (10, 3, 64, 64)
        frames = frames.reshape(-1, IMG_SIZE, IMG_SIZE)  # (30, 64, 64)
        return frames, self.y[idx]


# ─────────────────────────────────────────────
# 4. ARCHITECTURE CNN
# ─────────────────────────────────────────────
class MoSLCNN(nn.Module):
    """
    CNN à 3 couches convolutionnelles pour la classification MoSL.
    Entrée: (batch, frames*3, 64, 64) = (batch, 30, 64, 64)
    """

    def __init__(self, num_classes, in_channels=FRAMES_PER_VIDEO * 3):
        super(MoSLCNN, self).__init__()

        # Bloc convolutionnel 1
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),          # 64 → 32
            nn.Dropout2d(0.25),
        )

        # Bloc convolutionnel 2
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),          # 32 → 16
            nn.Dropout2d(0.25),
        )

        # Bloc convolutionnel 3
        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),          # 16 → 8
            nn.Dropout2d(0.25),
        )

        # Classificateur fully-connected
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 8 * 8, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.classifier(x)
        return x


# ─────────────────────────────────────────────
# 5. BOUCLE D'ENTRAÎNEMENT
# ─────────────────────────────────────────────
def train_one_epoch(model, loader, criterion, optimizer):
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for inputs, labels in loader:
        inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * inputs.size(0)
        _, predicted = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total += labels.size(0)

    return total_loss / total, correct / total


def evaluate(model, loader, criterion):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []

    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
            outputs = model(inputs)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * inputs.size(0)
            _, predicted = outputs.max(1)
            correct += predicted.eq(labels).sum().item()
            total += labels.size(0)

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    return total_loss / total, correct / total, all_preds, all_labels


# ─────────────────────────────────────────────
# 6. VISUALISATIONS
# ─────────────────────────────────────────────
def plot_training_curves(history):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    epochs_range = range(1, len(history["train_loss"]) + 1)

    # Courbe de perte
    axes[0].plot(epochs_range, history["train_loss"], label="Train Loss", color="steelblue")
    axes[0].plot(epochs_range, history["val_loss"],   label="Val Loss",   color="tomato")
    axes[0].set_title("Perte (Loss)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Courbe d'accuracy
    axes[1].plot(epochs_range, history["train_acc"], label="Train Acc", color="steelblue")
    axes[1].plot(epochs_range, history["val_acc"],   label="Val Acc",   color="tomato")
    axes[1].set_title("Précision (Accuracy)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("training_curves.png", dpi=150)
    plt.show()
    print("Courbes sauvegardées → training_curves.png")


def plot_confusion_matrix(y_true, y_pred, categories):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=categories,
        yticklabels=categories,
    )
    plt.title("Matrice de Confusion")
    plt.ylabel("Vraie classe")
    plt.xlabel("Classe prédite")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=150)
    plt.show()
    print("Matrice sauvegardée → confusion_matrix.png")


# ─────────────────────────────────────────────
# 7. PIPELINE PRINCIPAL
# ─────────────────────────────────────────────
def main():
    # ── Chargement ──────────────────────────
    print("=" * 55)
    print("  MoSL Classification — Chargement du dataset")
    print("=" * 55)
    X, y = load_dataset(DATASET_PATH, CATEGORIES)
    print(f"\nDataset chargé: {X.shape[0]} vidéos | forme: {X.shape}")
    print(f"Distribution des classes: { {CATEGORIES[i]: int((y == i).sum()) for i in range(len(CATEGORIES))} }")

    # ── Split train / test ───────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y
    )
    print(f"\nTrain: {len(X_train)} | Test: {len(X_test)}")

    train_dataset = SignLanguageDataset(X_train, y_train)
    test_dataset  = SignLanguageDataset(X_test,  y_test)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
    test_loader  = DataLoader(test_dataset,  batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    # ── Modèle ──────────────────────────────
    model     = MoSLCNN(num_classes=len(CATEGORIES)).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nModèle: {total_params:,} paramètres entraînables")

    # ── Entraînement ────────────────────────
    print("\n" + "=" * 55)
    print("  Entraînement")
    print("=" * 55)

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_acc = 0.0

    for epoch in tqdm(range(1, EPOCHS + 1), desc="Epochs"):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer)
        val_loss,   val_acc, _, _ = evaluate(model, test_loader, criterion)
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        # Sauvegarde du meilleur modèle
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), MODEL_SAVE_PATH)

        # Affichage toutes les 5 epochs
        if epoch % 5 == 0 or epoch == 1:
            print(
                f"  Epoch {epoch:3d}/{EPOCHS} | "
                f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
                f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}"
            )

    print(f"\nMeilleure Val Accuracy: {best_val_acc:.4f}")
    print(f"Modèle sauvegardé → {MODEL_SAVE_PATH}")

    # ── Évaluation finale ───────────────────
    print("\n" + "=" * 55)
    print("  Évaluation finale sur le jeu de test")
    print("=" * 55)

    # Charger le meilleur modèle
    model.load_state_dict(torch.load(MODEL_SAVE_PATH, map_location=DEVICE))
    _, test_acc, y_pred, y_true = evaluate(model, test_loader, criterion)

    print(f"\nTest Accuracy: {test_acc:.4f} ({test_acc * 100:.2f}%)")
    print("\nRapport de classification:")
    print(classification_report(y_true, y_pred, target_names=CATEGORIES))

    # ── Visualisations ──────────────────────
    plot_training_curves(history)
    plot_confusion_matrix(y_true, y_pred, CATEGORIES)

    print("\n" + "=" * 55)
    print("  Terminé.")
    print("=" * 55)


if __name__ == "__main__":
    main()
