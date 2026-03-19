import os
import glob
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import pandas as pd
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GATConv, global_mean_pool
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error, r2_score
import matplotlib.pyplot as plt

# --- CONFIG ---
DATA_DIR = "/home/thomas.jacquemont/cenir_thomas.jacquemont/PREP_AVC/Stroke_Connectomics/Data/Connectomes_matrix/All"
TARGET_FILE = "/home/thomas.jacquemont/cenir_thomas.jacquemont/PREP_AVC/DeepLearning_Motor_Prediction/PREP_Database/Base_PREP_Thomas.csv"
TARGET_COL = 'FM_imput_M3'
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

EPOCHS = 200
BATCH_SIZE = 4
LR = 5e-5
PATIENCE = 40
N_FOLDS = 5
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)


# --- DATA ---
def load_connectome_as_graph(subject_id, y_value):
    files = glob.glob(os.path.join(DATA_DIR, f"connectome_{subject_id}*.csv"))
    if not files:
        return None

    mat = pd.read_csv(files[0], header=None).values.astype(np.float32)
    mat = (mat - np.mean(mat)) / np.std(mat)  # z-score sur les valeurs globales

    # Features nodales enrichies
    degree = mat.sum(axis=1)
    strength = np.mean(mat, axis=1)
    std_conn = np.std(mat, axis=1)
    node_feat = np.stack([degree, strength, std_conn], axis=1)
    node_feat = (node_feat - node_feat.mean(axis=0)) / node_feat.std(axis=0)

    # Edges
    row, col = np.where(mat != 0)
    edge_index = torch.tensor(np.vstack([row, col]), dtype=torch.long)

    # Création du graphe
    g = Data(
        x=torch.tensor(node_feat, dtype=torch.float32),
        edge_index=edge_index,
        y=torch.tensor([y_value / 60.0], dtype=torch.float32),  # normalisé 0–1
    )
    return g


# --- Chargement des données ---
df = pd.read_csv(TARGET_FILE)
graphs = []
for _, row in df.iterrows():
    g = load_connectome_as_graph(row["numero"], row[TARGET_COL])
    if g:
        graphs.append(g)
print(f"✅ {len(graphs)} graphes chargés.")


# --- MODEL ---
class ConnectomeGAT(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.gat1 = GATConv(in_channels, 32, heads=4, dropout=0.3)
        self.gat2 = GATConv(32 * 4, 64, heads=4, dropout=0.3, concat=False)
        self.lin1 = nn.Linear(64, 32)
        self.lin2 = nn.Linear(32, 1)

    def forward(self, x, edge_index, batch):
        x = F.relu(self.gat1(x, edge_index))
        x = F.relu(self.gat2(x, edge_index))
        x = global_mean_pool(x, batch)
        x = F.relu(self.lin1(x))
        return self.lin2(x)


# --- TRAINING ---
def train_one_fold(train_graphs, val_graphs, fold_idx):
    train_loader = DataLoader(train_graphs, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_graphs, batch_size=BATCH_SIZE)

    model = ConnectomeGAT(in_channels=3).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=1e-5)
    criterion = nn.MSELoss()

    best_val_loss = np.inf
    best_epoch = 0
    patience_counter = 0

    train_losses, val_losses, val_maes = [], [], []

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0
        for batch in train_loader:
            batch = batch.to(DEVICE)
            optimizer.zero_grad()
            preds = model(batch.x, batch.edge_index, batch.batch)
            loss = criterion(preds, batch.y.view(-1, 1))
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        train_loss = total_loss / len(train_loader)

        # Validation
        model.eval()
        val_preds, val_true = [], []
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(DEVICE)
                preds = model(batch.x, batch.edge_index, batch.batch)
                val_preds.extend(preds.cpu().numpy())
                val_true.extend(batch.y.view(-1, 1).cpu().numpy())

        val_preds = np.array(val_preds) * 60  # remettre dans l’échelle réelle
        val_true = np.array(val_true) * 60
        val_loss = np.mean((val_preds - val_true) ** 2)
        val_mae = mean_absolute_error(val_true, val_preds)
        val_r2 = r2_score(val_true, val_preds)

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        val_maes.append(val_mae)

        if epoch % 20 == 0:
            print(f"[Fold {fold_idx}] Epoch {epoch}/{EPOCHS} | Train Loss: {train_loss:.4f} | Val MAE: {val_mae:.2f} | Val R²: {val_r2:.3f}")

        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            patience_counter = 0
            torch.save(model.state_dict(), f"best_model_fold{fold_idx}.pt")
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                print(f"⚠️ Early stopping at epoch {epoch}")
                break

    # Plot courbes
    plt.figure(figsize=(8, 4))
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Val Loss")
    plt.plot(val_maes, label="Val MAE")
    plt.legend()
    plt.title(f"Fold {fold_idx} — courbes d’entraînement")
    plt.xlabel("Epochs")
    plt.show()

    # Scatter vrai vs prédit
    plt.figure(figsize=(5, 5))
    plt.scatter(val_true, val_preds, alpha=0.6)
    plt.plot([0, 60], [0, 60], "--", color="red")
    plt.xlabel("Vrai score moteur")
    plt.ylabel("Score prédit")
    plt.title(f"Fold {fold_idx} — Vrai vs prédit")
    plt.show()

    return val_mae, val_loss


# --- K-FOLD ---
kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
maes, losses = [], []

for fold, (train_idx, val_idx) in enumerate(kf.split(graphs), 1):
    train_graphs = [graphs[i] for i in train_idx]
    val_graphs = [graphs[i] for i in val_idx]
    fold_mae, fold_loss = train_one_fold(train_graphs, val_graphs, fold)
    maes.append(fold_mae)
    losses.append(fold_loss)

print("\n----------------------------")
print("Résultats 5-Fold Cross-Validation :")
print(f"MAE moyen : {np.mean(maes):.2f} ± {np.std(maes):.2f}")
print(f"MSE moyen : {np.mean(losses):.2f} ± {np.std(losses):.2f}")
print("----------------------------")
