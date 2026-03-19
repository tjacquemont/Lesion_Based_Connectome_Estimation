#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Connection-wise partial Spearman correlation (residual-based)
Author: thomas.jacquemont
Date: 2025-10-30
"""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from mne.stats import fdr_correction
from statsmodels.stats.multitest import multipletests

# ===============================
# CONFIG
# ===============================
#input_csv    = Path("/home/thomas.jacquemont/cenir_thomas.jacquemont/PREP_AVC/Stroke_Connectomics/Results/Outliers_detection/Results_without_HM-118_RA-95/All_csv_v1.csv") 
# out_dir      = Path("/home/thomas.jacquemont/cenir_thomas.jacquemont/PREP_AVC/Stroke_Connectomics/Results/Outliers_detection/Results_without_HM-118_RA-95")
out_dir      = Path("/home/thomas.jacquemont/cenir_thomas.jacquemont/PREP_AVC/Stroke_Connectomics/Results/Tractotron_Analysis/")
input_csv    = Path("/home/thomas.jacquemont/cenir_thomas.jacquemont/PREP_AVC/Stroke_Connectomics/Results/Tractotron_Analysis/All_csv_v1.csv") 
clinical_csv = Path('/network/iss/cenir/analyse/irm/users/thomas.jacquemont/PREP_AVC/DeepLearning_Motor_Prediction/PREP_Database/Base_PREP_Thomas.csv')

outcome_cols = ["FM_J7", "FM_imput_M3", "FM_M3_J7_Max_Recovery_ratio", "ARAT_imput_M3"]
covar_cols   = ["Age", "Volume"]
lateral_col  = "COTE_D"
alpha = 0.05

# ===============================
# PARTIAL SPEARMAN (résidus)
# ===============================
def partial_spearman(x, y, covars, n_boot=2000, ci=95, random_state=None):
    """
    Compute partial Spearman correlation controlling for covars.
    Returns:
        r, p, ci_low, ci_high
    where ci_* is the bootstrap percentile CI for r.
    """
    mask = np.isfinite(x) & np.isfinite(y) & np.all(np.isfinite(covars), axis=1)
    x = x[mask]; y = y[mask]; C = covars[mask]

    # Pas assez de données
    if len(x) < 4:
        return np.nan, np.nan, np.nan, np.nan

    # Rang + régression pour obtenir les résidus (partial Spearman)
    xr = stats.rankdata(x)
    yr = stats.rankdata(y)
    C = sm.add_constant(C, has_constant="add")
    rx = sm.OLS(xr, C).fit().resid
    ry = sm.OLS(yr, C).fit().resid

    # Si aucune variance → corrélation impossible
    if np.std(rx) == 0 or np.std(ry) == 0:
        return np.nan, np.nan, np.nan, np.nan

    # Corrélation principale
    r, p = stats.pearsonr(rx, ry)

    # === Bootstrap de rho sur les résidus ===
    rng = np.random.default_rng(random_state)
    n = len(rx)
    boot_r = []

    for _ in range(n_boot):
        idx = rng.integers(0, n, n)  # tirage avec remise
        # Pearson sur les résidus ré-échantillonnés
        try:
            r_b, _ = stats.pearsonr(rx[idx], ry[idx])
        except Exception:
            r_b = np.nan
        boot_r.append(r_b)

    boot_r = np.array(boot_r)
    # On enlève les NaN éventuels
    boot_r = boot_r[np.isfinite(boot_r)]
    if boot_r.size == 0:
        return r, p, np.nan, np.nan

    alpha_loc = (100 - ci) / 100.0
    ci_low = np.percentile(boot_r, 100 * alpha_loc / 2)
    ci_high = np.percentile(boot_r, 100 * (1 - alpha_loc / 2))

    return r, p, ci_low, ci_high


# ===============================
# MAIN ANALYSIS
# ===============================
def main():
    out_dir.mkdir(parents=True, exist_ok=True)
    tractotron_data = pd.read_csv(input_csv)
    clinical_data = pd.read_csv(clinical_csv)
    print(f"📂 Loaded data: {tractotron_data.shape[0]} rows, {tractotron_data.shape[1]} columns")
    
    # Vérifier la présence des colonnes nécessaires
    for col in outcome_cols + covar_cols + [lateral_col]:
        if col not in clinical_data.columns:
            raise ValueError(f"Missing column: {col}")

    exclude = ["numero"]
    tract_cols = [c for c in tractotron_data.columns if c not in exclude]

    print(f"🔍 Found {len(tract_cols)} features to test.")
    
    design = tractotron_data.merge(clinical_data, on="numero", how="inner")

    # Groupes
    groups = {
        "ALL": np.ones(len(design), dtype=bool),
        "RightStroke": (design[lateral_col] == 1),
        "LeftStroke": (design[lateral_col] == 0),
    }

    for group_name, mask in groups.items():
        df_g = design.loc[mask].copy()
        if df_g.shape[0] < 5:
            print(f"⚠️ {group_name}: too few subjects ({df_g.shape[0]}), skipping.")
            continue

        print(f"\n=== {group_name} ({df_g.shape[0]} subjects) ===")
        C = df_g[covar_cols].to_numpy(dtype=float)

        for y_col in outcome_cols:
            y = df_g[y_col].to_numpy(dtype=float)
            r_vals = []
            p_vals = []
            ci_low_vals = []
            ci_high_vals = []
            names = []

            for col in tract_cols:
                x = df_g[col].to_numpy(dtype=float)
                r, p, ci_low, ci_high = partial_spearman(x, y, C, n_boot=2000, ci=95, random_state=42)
                r_vals.append(r)
                p_vals.append(p)
                ci_low_vals.append(ci_low)
                ci_high_vals.append(ci_high)
                names.append(col)

            res = pd.DataFrame({
                "feature": names,
                "partial_r": r_vals,
                "partial_p": p_vals,
                "partial_r_ci_low": ci_low_vals,
                "partial_r_ci_high": ci_high_vals,
            })

            # FDR et Bonferroni
            reject_fdr, qvals = fdr_correction(np.nan_to_num(res["partial_p"].values, nan=1.0), alpha=alpha)
            res["partial_q"] = qvals
            res["fdr_sig"] = reject_fdr

            reject_bonf, p_bonf, _, _ = multipletests(
                np.nan_to_num(res["partial_p"].values, nan=1.0),
                alpha=alpha,
                method="bonferroni"
            )
            res["bonferroni_p"] = p_bonf
            res["bonferroni_sig"] = reject_bonf

            res = res.sort_values("partial_p")

            out_path = out_dir / f"{group_name}_partialSpearman_{y_col}_with_95CI.csv"
            res.to_csv(out_path, index=False)
            print(f"✅ Saved: {out_path}")

    print("\n🎯 Partial Spearman residual-based analysis completed!")


if __name__ == "__main__":
    main()
