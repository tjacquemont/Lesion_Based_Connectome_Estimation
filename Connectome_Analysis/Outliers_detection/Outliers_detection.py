#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Nov  5 13:31:15 2025

@author: thomas.jacquemont
"""

import pandas as pd
import statsmodels.api as sm
import numpy as np
from scipy.stats import spearmanr
import matplotlib.pyplot as plt

def residualize(y, covariates):
    X = sm.add_constant(covariates)
    model = sm.OLS(y, X).fit()
    return model.resid

df_disc = pd.read_csv("/home/thomas.jacquemont/cenir_thomas.jacquemont/PREP_AVC/Stroke_Connectomics/Results/Tractotron_Analysis/All_csv_v1.csv")  
df_cov = pd.read_csv("/home/thomas.jacquemont/cenir_thomas.jacquemont/PREP_AVC/DeepLearning_Motor_Prediction/PREP_Database/Base_PREP_Thomas.csv")         

covariates = ['Age', 'Volume']

# 2️⃣ Modèle linéaire : score_moteur ~ age + volume
motor_score = 'FM_J7'
# motor_score ='FM_M3_J7_Max_Recovery_ratio'
df_cov = df_cov[['numero'] + covariates + [motor_score]]
df =  df_disc.merge(df_cov, on="numero", how='inner').dropna()

df["motor_resid"] = residualize(df[motor_score], df[covariates])


# === 3️⃣ Analyse par tract ===
results = []
influences_par_patient = {num: 0 for num in df["numero"]}

for tract in df_disc.columns[1:]:  # exclure la colonne 'numero'
    # Résidus du tract (contrôle âge + volume)
    df[f"{tract}_resid"] = residualize(df[tract], df[covariates])

    # OLS pour Cook : résidus_moteur ~ résidus_tract
    X = sm.add_constant(df[[f"{tract}_resid"]])
    y = df["motor_resid"]
    model = sm.OLS(y, X).fit()

    # Calcul de la distance de Cook
    influence = model.get_influence()
    cooks_d = influence.cooks_distance[0]
    seuil = 4 / len(df)
    mask = cooks_d <= seuil
    influents = df.loc[~mask, "numero"].tolist()
    
    for num in influents:
        influences_par_patient[num] += 1

    # Corrélations Spearman (avec et sans influents)
    rho_full, p_full = spearmanr(df["motor_resid"], df[f"{tract}_resid"])
    rho_clean, p_clean = spearmanr(df.loc[mask, "motor_resid"], df.loc[mask, f"{tract}_resid"])

    results.append({
        "tract": tract,
        "rho_full": rho_full,
        "p_full": p_full,
        "rho_clean": rho_clean,
        "p_clean": p_clean,
        "n_influents": len(influents),
        "ids_influents": influents
    })

# === 4️⃣ Résumé global ===
res_df = pd.DataFrame(results)
res_df["delta_rho"] = res_df["rho_clean"] - res_df["rho_full"]
res_df = res_df.sort_values("p_clean")

print("\n=== Résultats principaux (triés par p_clean) ===")
print(res_df[["tract", "rho_full", "p_full", "rho_clean", "p_clean", "n_influents", "delta_rho"]])

# Sauvegarde facultative
res_df.to_csv(f"/home/thomas.jacquemont/cenir_thomas.jacquemont/PREP_AVC/Stroke_Connectomics/Results/Outliers_detection/{motor_score}_resultats_cook_par_tract.csv", index=False)

n_tracts = len(df_disc.columns) - 1
patient_summary = pd.DataFrame({
    "numero": list(influences_par_patient.keys()),
    "n_influences": list(influences_par_patient.values())
})
patient_summary["pct_influences"] = 100 * patient_summary["n_influences"] / n_tracts
patient_summary = patient_summary.sort_values("pct_influences", ascending=False)

print("\n=== Pourcentage de tracts où chaque patient est influent ===")
print(patient_summary)

# Sauvegarde facultative
patient_summary.to_csv(f"/home/thomas.jacquemont/cenir_thomas.jacquemont/PREP_AVC/Stroke_Connectomics/Results/Outliers_detection/{motor_score}_patients_influents_summary.csv", index=False)