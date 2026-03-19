import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

# -------------------------------------------------
# CONFIG
# -------------------------------------------------
TRACTO_CSV = "/home/thomas.jacquemont/cenir_thomas.jacquemont/PREP_AVC/Stroke_Connectomics/Results/Tractotron_Analysis/All_csv_v1.csv"
META_CSV = "/home/thomas.jacquemont/cenir_thomas.jacquemont/PREP_AVC/DeepLearning_Motor_Prediction/PREP_Database/Base_PREP_Thomas.csv"
SUBJECT_COL = "numero"
TARGET_COL = "FM_M3_J7_Max_Recovery_ratio_binaire" # FM_M3_J7_Max_Recovery_ratio_binaire, Categorie_M3_FM_binaire ou autre colonne cible binaire (0/1)
COVARS = ["Age", "Volume"]
FM_J7_COL = "FM_J7"

N_SPLITS = 5
N_COMPONENTS_PCA = 75
use_pca = False
SEED = 42
np.random.seed(SEED)

# -------------------------------------------------
# 1. Charger les données et fusion
# -------------------------------------------------
df_tracto = pd.read_csv(TRACTO_CSV)
df_meta = pd.read_csv(META_CSV)

# Garder les colonnes utiles : sujet, cible, FM_J7, covariables
cols_keep = [SUBJECT_COL, TARGET_COL, FM_J7_COL] + COVARS
df_meta = df_meta[cols_keep].dropna(subset=[TARGET_COL])

df = pd.merge(df_meta, df_tracto, on=SUBJECT_COL, how="inner")

print(f"[INFO] Fusion réussie : {df.shape[0]} sujets, {df.shape[1]-len(cols_keep)} features tracto")

# -------------------------------------------------
# 2. Définir X et y
# -------------------------------------------------
y = df[TARGET_COL].astype(int).values

# Features tracto + FM_J7
tracto_features = [c for c in df.columns if c not in [SUBJECT_COL, TARGET_COL, FM_J7_COL] + COVARS]
X_tracto = df[tracto_features].values
FM_J7 = df[[FM_J7_COL]].values
covars = df[COVARS].values
subject_ids = df[SUBJECT_COL].values

print(f"[INFO] {len(tracto_features)} features tracto, {covars.shape[1]} covariables")

# -------------------------------------------------
# 3. Fonction pour retirer effet des covariables
# -------------------------------------------------
def remove_covariate_effect(X_train, X_test, cov_train, cov_test):
    """Regresse chaque feature X sur les covariables (Age, Volume)
    et retourne les résidus (corrigés des covariables)."""
    X_train_corr = np.zeros_like(X_train)
    X_test_corr = np.zeros_like(X_test)
    for i in range(X_train.shape[1]):
        model = LinearRegression()
        model.fit(cov_train, X_train[:, i])
        X_train_corr[:, i] = X_train[:, i] - model.predict(cov_train)
        X_test_corr[:, i] = X_test[:, i] - model.predict(cov_test)
    return X_train_corr, X_test_corr

# -------------------------------------------------
# 4. Modèles de classification
# -------------------------------------------------
models = {
    "LogisticRegression": LogisticRegression(max_iter=5000, C=1.0, solver='lbfgs',
                                             class_weight='balanced', random_state=SEED),
    "RandomForest": RandomForestClassifier(n_estimators=300, min_samples_leaf=3,
                                           class_weight='balanced', random_state=SEED, n_jobs=-1),
    "GBDT": GradientBoostingClassifier(n_estimators=300, learning_rate=0.05,
                                       max_depth=3, random_state=SEED),
    "SVM": SVC(kernel='rbf', C=1.0, gamma='scale',
               probability=True, class_weight='balanced', random_state=SEED)
}

# -------------------------------------------------
# 5. Cross-validation avec correction des covariables
# -------------------------------------------------
def evaluate_model_cv(model, X_tracto, FM_J7, covars, y, subject_ids, model_name,
                      models_covars=True, only_covars=True):
    kf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    accs, aucs, f1s = [], [], []
    misclassified_counts = pd.Series(0, index=subject_ids)

    for fold, (train_idx, val_idx) in enumerate(kf.split(X_tracto, y), 1):
        X_tr, X_val = X_tracto[train_idx], X_tracto[val_idx]
        cov_tr, cov_val = covars[train_idx], covars[val_idx]
        FM_tr, FM_val = FM_J7[train_idx], FM_J7[val_idx]
        y_tr, y_val = y[train_idx], y[val_idx]
        ids_val = subject_ids[val_idx]

        # Corriger l’effet des covariables
        X_tr_corr, X_val_corr = remove_covariate_effect(X_tr, X_val, cov_tr, cov_val)
        FM_tr_corr, FM_val_corr = remove_covariate_effect(FM_tr, FM_val, cov_tr, cov_val)

        # Définir X final
        if models_covars:
            X_tr_full = np.hstack([FM_tr_corr, X_tr_corr])
            X_val_full = np.hstack([FM_val_corr, X_val_corr])
        else:
            X_tr_full = X_tr_corr
            X_val_full = X_val_corr
        if only_covars:
            X_tr_full = FM_tr_corr
            X_val_full = FM_val_corr

        # Standardisation + PCA
        scaler = StandardScaler()
        X_tr_scaled = scaler.fit_transform(X_tr_full)
        X_val_scaled = scaler.transform(X_val_full)
        if use_pca:
            pca = PCA(n_components=min(N_COMPONENTS_PCA, X_tr_scaled.shape[1]), random_state=SEED)
            X_tr_scaled = pca.fit_transform(X_tr_scaled)
            X_val_scaled = pca.transform(X_val_scaled)

        # Entraînement et prédiction
        model.fit(X_tr_scaled, y_tr)
        y_pred = model.predict(X_val_scaled)
        y_prob = model.predict_proba(X_val_scaled)[:, 1] if hasattr(model, "predict_proba") else y_pred

        # Métriques
        acc = accuracy_score(y_val, y_pred)
        f1 = f1_score(y_val, y_pred)
        auc = roc_auc_score(y_val, y_prob)
        accs.append(acc); f1s.append(f1); aucs.append(auc)

        # Identifier les patients mal classés
        misclassified_ids = ids_val[y_pred != y_val]
        misclassified_counts.loc[misclassified_ids] += 1

        print(f"[{model_name}] Fold {fold}: Acc={acc:.2f} | F1={f1:.2f} | AUC={auc:.2f}")
        if len(misclassified_ids) > 0:
            print(f"    → Misclassified subjects: {list(misclassified_ids)}")

    # Résumé des patients systématiquement mal classés
    consistently_misclassified = misclassified_counts[misclassified_counts >= (N_SPLITS)].index.tolist()

    print(f"\n[{model_name}] Moyenne : "
          f"Acc={np.mean(accs):.2f}±{np.std(accs):.2f}, "
          f"F1={np.mean(f1s):.2f}±{np.std(f1s):.2f}, "
          f"AUC={np.mean(aucs):.2f}±{np.std(aucs):.2f}")

    if consistently_misclassified:
        print(f"→ Subjects systematically misclassified in {N_SPLITS} folds: {consistently_misclassified}\n")
    else:
        print("→ No systematically misclassified subjects.\n")

    return {
        "Acc": (np.mean(accs), np.std(accs)),
        "F1": (np.mean(f1s), np.std(f1s)),
        "AUC": (np.mean(aucs), np.std(aucs)),
        "Misclassified": misclassified_counts.sort_values(ascending=False)
    }


# -------------------------------------------------
# 6. Évaluation
# -------------------------------------------------
all_results = {}
for name, model in models.items():
    print("====================================")
    print(f"Évaluation du modèle : {name}")
    all_results[name] = evaluate_model_cv(model, X_tracto, FM_J7, covars, y, subject_ids, name)

# -------------------------------------------------
# 7. Résumé final
# -------------------------------------------------
print("====================================")
print("RÉSUMÉ FINAL :")
for name, res in all_results.items():
    print(f"{name:>18} | Acc={res['Acc'][0]:.2f}±{res['Acc'][1]:.2f} "
          f"| F1={res['F1'][0]:.2f}±{res['F1'][1]:.2f} "
          f"| AUC={res['AUC'][0]:.2f}±{res['AUC'][1]:.2f}")

