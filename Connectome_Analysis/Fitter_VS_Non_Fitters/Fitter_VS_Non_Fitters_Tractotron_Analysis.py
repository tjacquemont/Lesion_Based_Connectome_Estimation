#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Nov 12 15:43:25 2025

@author: thomas.jacquemont
"""
import os
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

# Fitter ans non fitters according to the clustering algorythme of the whole cohorte 
Proportionnal_patients = ['PM-01', 'DC-02', 'GM-03', 'LH-06', 'LS-08', 'AM-09', 'DM-10', 'CV-11', 'DM-13', 'TE-14', 'CC-17', 'SO-20', 'MN-21', 'MA-24', 'SD-26', 'BD-28', 'DM-29', 'OA-30', 'TO-31', 'RF-35', 'AD-36', 'BH-40', 'LA-41', 'CC-44', 'LA-45', 'VS-46', 'AN-48', 'GE-49', 'CH-50', 'FM-52', 'RM-54', 'GA-57', 'SJ-59', 'BY-60', 'LP-61', 'DE-62', 'DM-65', 'SI-69', 'MR-70', 'DP-71', 'CG-72', 'BM-74', 'PS-75', 'HJ-77', 'MJ-79', 'SJ-80', 'PZ-85', 'TG-89', 'WO-91', 'LF-94', 'RA-95', 'PB-96', 'CL-98', 'CJ-99', 'RR-100', 'HS-106', 'AJ-107', 'TJ-109', 'GO-110', 'GM-111', 'PG-112', 'FJ-114', 'LC-116', 'KC-117', 'HM-118', 'AF-119', 'CC-126', 'HF-127', 'FV-134', 'MV-135', 'LG-137', 'QJ-140', 'TH-141', 'FD-143', 'GC-144', 'BI-145', 'JA-147', 'RM-148', 'BD-149', 'HP-153', 'BA-157', 'FO-158', 'FT-162', 'GX-163', 'KB-166', 'GC-171', 'KM-173', 'GB-175', 'GJ-178', 'RJ-177', 'SM-181', 'OJ-182', 'HD-183', 'LZ-185', 'PD-186', 'CR-187', 'HA-188', 'MT-189', 'LA-190', 'RM-192', 'DM-193', 'CF-195', 'MH-197', 'BS-198', 'BF-199', 'LV-201', 'SI-202', 'BH-204', 'EP-206', 'PT-207', 'AS-211', 'VS-212', 'TD-215', 'IA-216', 'LM-218', 'GL-219', 'BA-223', 'OA-224', 'BA-225', 'DS-226', 'ME-228', 'GY-229', 'FF-232', 'FE-236']
Non_proportionnal_patient = ['TS-05', 'TW-12', 'BL-15', 'MA-16', 'MS-18', 'SC-19', 'YT-23', 'FL-25', 'ZA-27', 'OK-32', 'DL-34', 'VJ-37', 'KJ-38', 'BN-42', 'GJ-47', 'CA-51', 'BM-55', 'CJ-63', 'PB-64', 'EA-67', 'CA-68', 'AR-73', 'ML-84', 'FG-86', 'GP-88', 'AD-90', 'SP-93', 'VA-97', 'MG-102', 'BH-104', 'FM-105', 'LF-113', 'MM-115', 'SR-120', 'HC-121', 'VI-124', 'DE-132', 'BM-133', 'SB-138', 'RM-142', 'RM-146', 'AT-150', 'SB-151', 'DF-152', 'BD-156', 'TF-160', 'CJ-161', 'BA-164', 'RP-167', 'NV-168', 'AA-170', 'FR-176', 'CF-180', 'MR-184', 'CL-209', 'MS-210', 'AF-213', 'BM-217', 'RC-220', 'BO-221', 'GR-230', 'AO-233']
Whole_population = Proportionnal_patients + Non_proportionnal_patient

############################# PARAMETERS ####################################"""
TRACTO_CSV = '/home/thomas.jacquemont/cenir_thomas.jacquemont/PREP_AVC/Stroke_Connectomics/Results/Tractotron_Analysis/All_csv_v1.csv'
output_directory = '/home/thomas.jacquemont/cenir_thomas.jacquemont/PREP_AVC/Stroke_Connectomics/Results/Fitters_VS_Non_Fitters'
COVARS = ["Age", "Volume"]
META_CSV = '/network/iss/cenir/analyse/irm/users/thomas.jacquemont/PREP_AVC/DeepLearning_Motor_Prediction/PREP_Database/Base_PREP_Thomas.csv'
SUBJECT_COL = "numero"
MANNWITHNEY_RESULTS_PATH = os.path.join(output_directory, 'Fitter_VS_NonFitters_Tractotron_Ananlysis.csv')

# Reading Data
tractotron_result_df = pd.read_csv(TRACTO_CSV)
clinical_csv = pd.read_csv(META_CSV)[[SUBJECT_COL] + COVARS]

# Adding Covariables
tractotron_with_cov = tractotron_result_df.merge(clinical_csv, on="numero", how="inner")

# Splitting the population
df_fitter = tractotron_with_cov.loc[tractotron_with_cov[SUBJECT_COL].isin(Proportionnal_patients)]
df_nonfitter = tractotron_with_cov.loc[tractotron_with_cov[SUBJECT_COL].isin(Non_proportionnal_patient)]

results = []

# Select numeric features (excluding covariates and 'group')
feature_cols = [c for c in tractotron_with_cov.columns if c not in clinical_csv.columns]

for col in feature_cols:
    # Regress each variable on covariates across all subjects
    df = tractotron_with_cov[[col] + COVARS + [SUBJECT_COL]].dropna()
    y = df[col]
    X = sm.add_constant(df[COVARS])
    model = sm.OLS(y, X).fit()
    df["residual"] = model.resid

    # Separate groups on residuals
    res_fit = df.loc[df[SUBJECT_COL].isin(Proportionnal_patients), 'residual']
    res_nonfit = df.loc[df[SUBJECT_COL].isin(Non_proportionnal_patient), 'residual']

    # Mann–Whitney test on residuals
    stat, p = mannwhitneyu(res_fit, res_nonfit, alternative="two-sided")

    # Mean of residuals (for interpretation)
    mean_fit = res_fit.mean()
    mean_nonfit = res_nonfit.mean()

    results.append({
        "variable": col,
        "mean_residual_fitter": mean_fit,
        "mean_residual_nonfitter": mean_nonfit,
        "p_uncorrected": p,
        "fitter > nonfitter": 1 if mean_fit > mean_nonfit else 0
    })

results_df = pd.DataFrame(results)

# Multiple comparison corrections
reject_fdr, p_fdr, _, _ = multipletests(results_df['p_uncorrected'], method='fdr_bh')
reject_bonf, p_bonf, _, _ = multipletests(results_df['p_uncorrected'], method='bonferroni')

results_df['p_fdr'] = p_fdr
results_df['p_bonferroni'] = p_bonf
results_df['significant_fdr'] = reject_fdr
results_df['significant_bonferroni'] = reject_bonf


# Sort by corrected p-value (FDR by default)
results_df = results_df.sort_values('p_fdr').reset_index(drop=True)
results_df.to_csv(MANNWITHNEY_RESULTS_PATH, index=False)


############################## MACHINE LEARNING ###############################
N_SPLITS = 5
N_COMPONENTS_PCA = 15
use_pca = False
SEED = 42
np.random.seed(SEED)

# -------------------------------------------------
# 1. Load and select significant features
# -------------------------------------------------
df_sig = pd.read_csv(MANNWITHNEY_RESULTS_PATH)
sig_features = df_sig.loc[df_sig["significant_fdr"], "variable"].tolist()

print(f"[INFO] {len(sig_features)} FDR-significant features retained.")

if len(sig_features) == 0:
    raise ValueError("No FDR-significant features found!")

# -------------------------------------------------
# 2. Load data and merge with covariates
# -------------------------------------------------
df_tracto = pd.read_csv(TRACTO_CSV)
df_meta = pd.read_csv(META_CSV)[[SUBJECT_COL] + COVARS]
df = pd.merge(df_tracto, df_meta, on=SUBJECT_COL, how="inner")

# Keep only subjects present in both groups
df = df[df[SUBJECT_COL].isin(Proportionnal_patients + Non_proportionnal_patient)].copy()

# Create binary target: 1 = fitter, 0 = non-fitter
df["target"] = df[SUBJECT_COL].isin(Proportionnal_patients).astype(int)

print(f"[INFO] Data loaded: {df.shape[0]} subjects, {len(sig_features)} features + covariates")

# -------------------------------------------------
# 3. Define X, y, covariates
# -------------------------------------------------
X = df[sig_features].values
y = df["target"].values
covars = df[COVARS].values
subject_ids = df[SUBJECT_COL].values

# -------------------------------------------------
# 4. Function to regress out covariate effects
# -------------------------------------------------
def remove_covariate_effect(X_train, X_test, cov_train, cov_test):
    """Regress each feature on covariates and return residuals."""
    X_train_corr = np.zeros_like(X_train)
    X_test_corr = np.zeros_like(X_test)
    for i in range(X_train.shape[1]):
        model = LinearRegression()
        model.fit(cov_train, X_train[:, i])
        X_train_corr[:, i] = X_train[:, i] - model.predict(cov_train)
        X_test_corr[:, i] = X_test[:, i] - model.predict(cov_test)
    return X_train_corr, X_test_corr

# -------------------------------------------------
# 5. Models
# -------------------------------------------------
models = {
    "LogisticRegression": LogisticRegression(max_iter=5000, C=1.0, solver='lbfgs',
                                             class_weight='balanced', random_state=SEED),
    "RandomForest": RandomForestClassifier(n_estimators=300, min_samples_leaf=3,
                                           class_weight='balanced', random_state=SEED, n_jobs=-1),
    "GBDT": GradientBoostingClassifier(n_estimators=300, learning_rate=0.05,
                                       max_depth=3, random_state=SEED),
    "SVM": SVC(kernel='rbf', C=1.0, gamma='scale',
               probability=True, class_weight='balanced', random_state=SEED),

}

# -------------------------------------------------
# 6. Cross-validation
# -------------------------------------------------
def evaluate_model_cv(model, X, covars, y, subject_ids, name):
    kf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    accs, aucs, f1s = [], [], []
    misclassified_counts = pd.Series(0, index=subject_ids)

    for fold, (train_idx, val_idx) in enumerate(kf.split(X, y), 1):
        X_tr, X_val = X[train_idx], X[val_idx]
        cov_tr, cov_val = covars[train_idx], covars[val_idx]
        y_tr, y_val = y[train_idx], y[val_idx]
        ids_val = subject_ids[val_idx]

        # Remove covariate effects
        X_tr_corr, X_val_corr = remove_covariate_effect(X_tr, X_val, cov_tr, cov_val)

        # Standardize (and optionally PCA)
        scaler = StandardScaler()
        X_tr_scaled = scaler.fit_transform(X_tr_corr)
        X_val_scaled = scaler.transform(X_val_corr)
        if use_pca:
            pca = PCA(n_components=min(N_COMPONENTS_PCA, X_tr_scaled.shape[1]), random_state=SEED)
            X_tr_scaled = pca.fit_transform(X_tr_scaled)
            X_val_scaled = pca.transform(X_val_scaled)

        # Train and evaluate
        model.fit(X_tr_scaled, y_tr)
        y_pred = model.predict(X_val_scaled)
        y_prob = model.predict_proba(X_val_scaled)[:, 1] if hasattr(model, "predict_proba") else y_pred

        acc = accuracy_score(y_val, y_pred)
        f1 = f1_score(y_val, y_pred)
        auc = roc_auc_score(y_val, y_prob)
        accs.append(acc); f1s.append(f1); aucs.append(auc)

        misclassified_ids = ids_val[y_pred != y_val]
        misclassified_counts.loc[misclassified_ids] += 1

        print(f"[{name}] Fold {fold}: Acc={acc:.2f} | F1={f1:.2f} | AUC={auc:.2f}")

    print(f"\n[{name}] Mean ± SD → "
          f"Acc={np.mean(accs):.2f}±{np.std(accs):.2f}, "
          f"F1={np.mean(f1s):.2f}±{np.std(f1s):.2f}, "
          f"AUC={np.mean(aucs):.2f}±{np.std(aucs):.2f}\n")

    return {
        "Acc": (np.mean(accs), np.std(accs)),
        "F1": (np.mean(f1s), np.std(f1s)),
        "AUC": (np.mean(aucs), np.std(aucs))
    }

# -------------------------------------------------
# 7. Evaluate all models
# -------------------------------------------------
all_results = {}
for name, model in models.items():
    print("====================================")
    print(f"Model: {name}")
    all_results[name] = evaluate_model_cv(model, X, covars, y, subject_ids, name)

# -------------------------------------------------
# 8. Summary
# -------------------------------------------------
print("====================================")
print("FINAL SUMMARY:")
for name, res in all_results.items():
    print(f"{name:>18} | Acc={res['Acc'][0]:.2f}±{res['Acc'][1]:.2f} "
          f"| F1={res['F1'][0]:.2f}±{res['F1'][1]:.2f} "
          f"| AUC={res['AUC'][0]:.2f}±{res['AUC'][1]:.2f}")
    
    
################################ DEEP LEARNING ################################
class MLP_PyTorch(nn.Module):
    def __init__(self, input_dim, hidden_dims=[64, 32, 16], dropout=0.3):
        super(MLP_PyTorch, self).__init__()
        layers = []
        in_dim = input_dim
        for h in hidden_dims:
            layers.append(nn.Linear(in_dim, h))
            layers.append(nn.BatchNorm1d(h))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            in_dim = h
        layers.append(nn.Linear(in_dim, 1))  # output layer (binary)
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x).squeeze(1)  # [batch_size]

# -------------------------------------------------
# PyTorch training function
# -------------------------------------------------
def train_torch_mlp(X_train, y_train, X_val, y_val,
                    input_dim, epochs=200, batch_size=8, lr=1e-4, weight_decay=1e-4, patience=20,
                    verbose=True):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Convert numpy to tensors
    X_train = torch.tensor(X_train, dtype=torch.float32)
    y_train = torch.tensor(y_train, dtype=torch.float32)
    X_val = torch.tensor(X_val, dtype=torch.float32)
    y_val = torch.tensor(y_val, dtype=torch.float32)

    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(X_val, y_val), batch_size=batch_size, shuffle=False)

    model = MLP_PyTorch(input_dim).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_val_loss = float("inf")
    patience_counter = 0
    best_state = None

    train_acc_hist, val_acc_hist = [], []

    for epoch in range(1, epochs + 1):
        model.train()
        train_preds, train_labels = [], []

        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            # Store predictions for training accuracy
            preds = (torch.sigmoid(logits) >= 0.5).float()
            train_preds.append(preds.detach().cpu().numpy())
            train_labels.append(yb.cpu().numpy())

        # Compute training accuracy
        train_preds = np.concatenate(train_preds)
        train_labels = np.concatenate(train_labels)
        train_acc = np.mean(train_preds == train_labels)
        train_acc_hist.append(train_acc)

        # Validation phase
        model.eval()
        val_preds, val_labels = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                logits = model(xb)
                probs = torch.sigmoid(logits)
                preds = (probs >= 0.5).float()
                val_preds.append(preds.cpu().numpy())
                val_labels.append(yb.numpy())
        val_preds = np.concatenate(val_preds)
        val_labels = np.concatenate(val_labels)
        val_acc = np.mean(val_preds == val_labels)
        val_acc_hist.append(val_acc)

        # Early stopping based on validation loss proxy
        val_loss = np.mean((val_preds - val_labels) ** 2)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = model.state_dict()
            patience_counter = 0
        else:
            patience_counter += 1

        # Print progress every few epochs
        if verbose and (epoch % 10 == 0 or epoch == 1):
            print(f"  Epoch {epoch:3d} | Train acc: {train_acc:.3f} | Val acc: {val_acc:.3f}")

        if patience_counter >= patience:
            if verbose:
                print(f"  Early stopping at epoch {epoch} (no improvement for {patience} epochs).")
            break

    # Restore best model
    if best_state is not None:
        model.load_state_dict(best_state)

    # Final validation predictions
    model.eval()
    with torch.no_grad():
        y_pred_prob = torch.sigmoid(model(X_val.to(device))).cpu().numpy()
    y_pred = (y_pred_prob >= 0.5).astype(int)

    # Optional summary plot or print
    if verbose:
        print(f"  Final training accuracy: {train_acc_hist[-1]:.3f}")
        print(f"  Final validation accuracy: {val_acc_hist[-1]:.3f}")

    return y_pred, y_pred_prob

# -------------------------------------------------
# 6. Cross-validation for PyTorch model
# -------------------------------------------------
def evaluate_torch_cv(X, covars, y, subject_ids, name="MLP_PyTorch"):
    kf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    accs, aucs, f1s = [], [], []

    for fold, (train_idx, val_idx) in enumerate(kf.split(X, y), 1):
        X_tr, X_val = X[train_idx], X[val_idx]
        cov_tr, cov_val = covars[train_idx], covars[val_idx]
        y_tr, y_val = y[train_idx], y[val_idx]

        # Remove covariate effects
        X_tr_corr, X_val_corr = remove_covariate_effect(X_tr, X_val, cov_tr, cov_val)

        # Standardize
        scaler = StandardScaler()
        X_tr_scaled = scaler.fit_transform(X_tr_corr)
        X_val_scaled = scaler.transform(X_val_corr)

        # Optionally PCA
        if use_pca:
            pca = PCA(n_components=min(N_COMPONENTS_PCA, X_tr_scaled.shape[1]), random_state=SEED)
            X_tr_scaled = pca.fit_transform(X_tr_scaled)
            X_val_scaled = pca.transform(X_val_scaled)

        # Train & evaluate MLP
        y_pred, y_prob = train_torch_mlp(X_tr_scaled, y_tr, X_val_scaled, y_val,
                                         input_dim=X_tr_scaled.shape[1],
                                         epochs=300, batch_size=8, lr=1e-3)

        acc = accuracy_score(y_val, y_pred)
        f1 = f1_score(y_val, y_pred)
        auc = roc_auc_score(y_val, y_prob)
        accs.append(acc); f1s.append(f1); aucs.append(auc)

        print(f"[{name}] Fold {fold}: Acc={acc:.2f} | F1={f1:.2f} | AUC={auc:.2f}")

    print(f"\n[{name}] Mean ± SD → "
          f"Acc={np.mean(accs):.2f}±{np.std(accs):.2f}, "
          f"F1={np.mean(f1s):.2f}±{np.std(f1s):.2f}, "
          f"AUC={np.mean(aucs):.2f}±{np.std(aucs):.2f}\n")

    return {
        "Acc": (np.mean(accs), np.std(accs)),
        "F1": (np.mean(f1s), np.std(f1s)),
        "AUC": (np.mean(aucs), np.std(aucs))
    }

# -------------------------------------------------
# 7. Run evaluation for PyTorch MLP
# -------------------------------------------------
print("====================================")
print("Model: MLP_PyTorch (Deep Learning)")
torch_results = evaluate_torch_cv(X, covars, y, subject_ids, name="MLP_PyTorch")

# Add to final summary
all_results["Deeplearning"] = torch_results

# -------------------------------------------------
# 8. Updated summary
# -------------------------------------------------
print("====================================")
print("FINAL SUMMARY:")
for name, res in all_results.items():
    print(f"{name:>18} | Acc={res['Acc'][0]:.2f}±{res['Acc'][1]:.2f} "
          f"| F1={res['F1'][0]:.2f}±{res['F1'][1]:.2f} "
          f"| AUC={res['AUC'][0]:.2f}±{res['AUC'][1]:.2f}")

