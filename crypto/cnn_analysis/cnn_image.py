from image_generation import image_gen, sql_to_df_between_2_date_OHLCVT

import numpy as np
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import joblib


class CandlesImageDataset(Dataset): # formate les données pour les envoyer à DataLoader
    def __init__(self, image_df):
        self.X = image_df["matrice"].to_list()
        self.y = image_df["label"].to_numpy().astype(np.int64)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        x = torch.tensor(self.X[idx], dtype=torch.float32)   # [15, 15]
        x = x.unsqueeze(0)                                   # [1, 15, 15]
        y = torch.tensor(self.y[idx], dtype=torch.long)
        return x, y

class PriceCNN(nn.Module):
    def __init__(self, n_classes=3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1), # 1 canal d'entrée, 32 canal en sortie
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),          # 15 -> 7
            nn.Dropout(0.25),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),             # 64*7*7 = 3136
            nn.Linear(3136, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, n_classes)
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)

    def save_weights(self, filename="cnn_best.pth", folder="Weights"):
        """Sauvegarde les poids du modèle dans le sous-dossier Weights/."""
        target_dir = Path(__file__).resolve().parent / folder
        target_dir.mkdir(parents=True, exist_ok=True)
        output_path = target_dir / filename
        torch.save(self.state_dict(), output_path)
        print(f"Poids sauvegardés dans {output_path}")
        return output_path

    def load_weights(self, filename="cnn_best.pth", folder="Weights", device=None):
        """Charge les poids du modèle depuis le sous-dossier Weights/."""
        target_path = Path(__file__).resolve().parent / folder / filename
        if not target_path.exists():
            raise FileNotFoundError(f"Fichier de poids introuvable: {target_path}")

        map_location = device if device is not None else torch.device("cpu")
        state_dict = torch.load(target_path, map_location=map_location)
        self.load_state_dict(state_dict)
        self.eval()
        print(f"Poids chargés depuis {target_path}")
        return target_path

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss, correct, total = 0.0, 0, 0

    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)

        optimizer.zero_grad()
        logits = model(xb)
        loss = criterion(logits, yb)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * xb.size(0)
        pred = logits.argmax(dim=1)
        correct += (pred == yb).sum().item()
        total += yb.size(0)

    return running_loss / total, correct / total

@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss, correct, total = 0.0, 0, 0

    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb)
        loss = criterion(logits, yb)

        running_loss += loss.item() * xb.size(0)
        pred = logits.argmax(dim=1)
        correct += (pred == yb).sum().item()
        total += yb.size(0)

    return running_loss / total, correct / total


def auto_training_config(train_size, device):
    """Définit automatiquement batch_size, learning rate et budget d'époques."""
    if train_size < 3000:
        batch_size = 32
        lr = 5e-4
        max_epochs = 45
        early_stop_patience = 7
    elif train_size < 10000:
        batch_size = 64
        lr = 8e-4
        max_epochs = 35
        early_stop_patience = 6
    else:
        batch_size = 128
        lr = 1e-3
        max_epochs = 30
        early_stop_patience = 5

    if device.type == "cpu":
        # Sur CPU, des batchs trop grands ralentissent fortement l'itération.
        batch_size = min(batch_size, 64)

    return {
        "batch_size": batch_size,
        "lr": lr,
        "max_epochs": max_epochs,
        "early_stop_patience": early_stop_patience,
    }

if __name__ == "__main__":
    # 1) Data
    df = sql_to_df_between_2_date_OHLCVT("2024-09-01 00:00:00", "2026-01-10 00:00:00", table="btcusdt_15min")
    train_df, scaler, _ = image_gen(df, train=True)

    df_val = sql_to_df_between_2_date_OHLCVT("2026-01-10 01:00:00", "2026-02-10 00:00:00")
    val_df,  _ = image_gen(df_val, train=False, scaler=scaler)
    print("taille de la base de donnée : ", len(train_df))

    train_ds = CandlesImageDataset(train_df)
    val_ds = CandlesImageDataset(val_df)

    # 3) Model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = auto_training_config(len(train_ds), device)

    train_loader = DataLoader(train_ds, batch_size=config["batch_size"], shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=config["batch_size"], shuffle=False)

    model = PriceCNN(n_classes=3).to(device)

    # Modification des poids des classes car 0 est omniprésent
    labels = train_df["label"].astype(int).to_numpy()
    counts = np.bincount(labels, minlength=3).astype(np.float32)
    counts = np.where(counts == 0, 1.0, counts) # évite division par zéro si classe absente
    weights = counts.sum() / (len(counts) * counts)
    weights = weights / weights.mean()
    class_weights = torch.tensor(weights, dtype=torch.float32, device=device)
    
    criterion = nn.CrossEntropyLoss(weight=class_weights)   
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2,
        min_lr=1e-5,
    )

    # 4) Train
    print(
        f"Auto-config | device={device} | batch_size={config['batch_size']} "
        f"| lr={config['lr']:.5f} | max_epochs={config['max_epochs']}"
    )

    best_val_acc = 0.0
    best_val_loss = float("inf")
    epochs_without_improve = 0

    for epoch in range(config["max_epochs"]): # config["max_epochs"]
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        va_loss, va_acc = evaluate(model, val_loader, criterion, device)
        scheduler.step(va_loss)
        current_lr = optimizer.param_groups[0]["lr"]

        print(
            f"Epoch {epoch+1:02d} | lr={current_lr:.6f} | "
            f"train loss={tr_loss:.4f} acc={tr_acc:.4f} | "
            f"val loss={va_loss:.4f} acc={va_acc:.4f}"
        )

        if va_loss < best_val_loss - 1e-4:
            best_val_loss = va_loss
            epochs_without_improve = 0
            if va_acc > best_val_acc:
                best_val_acc = va_acc
            model.save_weights("cnn_best_15min.pth")
            joblib.dump(scaler, "Weights/scaler_15min.joblib")
            continue

        epochs_without_improve += 1
        if epochs_without_improve >= config["early_stop_patience"]:
            print("Early stopping: arrêt pour limiter l'overfitting.")
            break

    print(f"Best val acc={best_val_acc:.4f} | Best val loss={best_val_loss:.4f}")