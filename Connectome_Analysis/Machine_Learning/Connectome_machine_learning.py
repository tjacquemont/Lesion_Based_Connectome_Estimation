import os
import glob
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

# -------------------------------------------------
# CONFIG
# -------------------------------------------------
CONNECTOME_DIR = "/home/thomas.jacquemont/cenir_thomas.jacquemont/PREP_AVC/Stroke_Connectomics/Data/Connectomes_matrix/All"
META_CSV = "/home/thomas.jacquemont/cenir_thomas.jacquemont/PREP_AVC/DeepLearning_Motor_Prediction/PREP_Database/Base_PREP_Thomas.csv"
SUBJECT_COL = "numero"
TARGET_COL = "Categorie_M3_FM_binaire" #FM_M3_J7_Max_Recovery_ratio_binaire, Categorie_M3_FM_binaire

N_SPLITS = 5
N_COMPONENTS_PCA = 12
SEED = 42
np.random.seed(SEED)


# -------------------------------------------------
# 1. Charger et vectoriser les connectomes
# -------------------------------------------------
def load_upper_triangle(mat):
    tri = mat[np.triu_indices_from(mat, k=1)]
    return tri

def load_connectome_vector(subject_id):
    pattern = os.path.join(CONNECTOME_DIR, f"connectome_{subject_id}*.csv")
    matches = glob.glob(pattern)
    if len(matches) == 0:
        return None
    mat = pd.read_csv(matches[0], header=None).values.astype(np.float32)
    mat = 0.5 * (mat + mat.T)
    np.fill_diagonal(mat, 0)
    mu, sigma = mat.mean(), mat.std() if mat.std() > 0 else 1.0
    mat = (mat - mu) / sigma
    return load_upper_triangle(mat)

df_meta = pd.read_csv(META_CSV)
df_meta = df_meta.dropna(subset=[TARGET_COL])

X_list, y_list, id_list = [], [], []
for _, row in df_meta.iterrows():
    sid = row[SUBJECT_COL]
    score = row[TARGET_COL]
    vec = load_connectome_vector(sid)
    if vec is not None:
        X_list.append(vec)
        y_list.append(score)
        id_list.append(sid)

X = np.array(X_list)
y = np.array(y_list)
print(f"[INFO] Sujets utilisables : {len(X)} ({np.sum(y==1)} bons, {np.sum(y==0)} faibles)")
print(f"[INFO] Dim brute : {X.shape[1]} features")


# -------------------------------------------------
# 2. Définir les modèles de classification
# -------------------------------------------------
models = {
    "LogisticRegression": LogisticRegression(max_iter=5000, C=1.0, solver='lbfgs', random_state=SEED),
    "RandomForest": RandomForestClassifier(n_estimators=300, min_samples_leaf=3, random_state=SEED, n_jobs=-1),
    "GBDT": GradientBoostingClassifier(n_estimators=300, learning_rate=0.05, max_depth=3, random_state=SEED),
    # ➕ Nouveau : SVM (avec probabilités pour ROC-AUC)
    "SVM": SVC(kernel='rbf', C=1.0, gamma='scale', probability=True, random_state=SEED)
}


# -------------------------------------------------
# 3. Cross-validation avec PCA dans chaque fold
# -------------------------------------------------
def evaluate_model_cv(model, X, y, model_name):
    kf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

    accs, aucs, f1s = [], [], []
    fold = 1
    for train_idx, val_idx in kf.split(X, y):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        # Standardisation et PCA dans le fold
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)

        pca = PCA(n_components=min(N_COMPONENTS_PCA, X_train_scaled.shape[1]), random_state=SEED)
        X_train_pca = pca.fit_transform(X_train_scaled)
        X_val_pca = pca.transform(X_val_scaled)

        # Entraînement
        model.fit(X_train_pca, y_train)

        # Prédiction
        y_pred = model.predict(X_val_pca)
        y_prob = model.predict_proba(X_val_pca)[:, 1] if hasattr(model, "predict_proba") else y_pred

        acc = accuracy_score(y_val, y_pred)
        f1 = f1_score(y_val, y_pred)
        auc = roc_auc_score(y_val, y_prob)

        accs.append(acc)
        f1s.append(f1)
        aucs.append(auc)

        print(f"[{model_name}] Fold {fold}: Acc={acc:.2f} | F1={f1:.2f} | AUC={auc:.2f}")
        fold += 1

    print(f"\n[{model_name}] Moyenne : "
          f"Acc={np.mean(accs):.2f}±{np.std(accs):.2f}, "
          f"F1={np.mean(f1s):.2f}±{np.std(f1s):.2f}, "
          f"AUC={np.mean(aucs):.2f}±{np.std(aucs):.2f}")

    return {
        "Acc": (np.mean(accs), np.std(accs)),
        "F1": (np.mean(f1s), np.std(f1s)),
        "AUC": (np.mean(aucs), np.std(aucs)),
    }


# -------------------------------------------------
# 4. Boucle sur les modèles
# -------------------------------------------------
all_results = {}
for name, model in models.items():
    print("\n====================================")
    print(f"Évaluation du modèle : {name}")
    res = evaluate_model_cv(model, X, y, name)
    all_results[name] = res


# -------------------------------------------------
# 5. Résumé final
# -------------------------------------------------
print("\n====================================")
print("RÉSUMÉ FINAL :")
for name, res in all_results.items():
    print(f"{name:>18} | Acc={res['Acc'][0]:.2f}±{res['Acc'][1]:.2f} "
          f"| F1={res['F1'][0]:.2f}±{res['F1'][1]:.2f} "
          f"| AUC={res['AUC'][0]:.2f}±{res['AUC'][1]:.2f}")
