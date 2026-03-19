#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Nov  7 15:53:10 2025

@author: thomas.jacquemont
"""

import pandas as pd
import os

# === Chargement des fichiers ===
# motor_score = 'FM_M3_J7_Max_Recovery_ratio' 
motor_score = 'FM_M3_J7_Max_Recovery_ratio' # FM_M3_J7_Max_Recovery_ratio
metrics_df = pd.read_csv(f"/home/thomas.jacquemont/cenir_thomas.jacquemont/PREP_AVC/Stroke_Connectomics/Results/Connectome_Topology_Analysis/subjects_nodal_metrics.csv")
corr_df = pd.read_csv(f"/home/thomas.jacquemont/cenir_thomas.jacquemont/PREP_AVC/Stroke_Connectomics/Results/Connectome_Topology_Analysis/Whole/partial_nodal_correlations_{motor_score}.csv")
out_directory = '/home/thomas.jacquemont/cenir_thomas.jacquemont/PREP_AVC/Stroke_Connectomics/Article/Supplementary_Tables/Connectomics_Tables'

# === Étape 1 : Filtrage des corrélations significatives ===
signif_corr = corr_df[corr_df["fdr_sig"] == True].copy()

# === Étape 2 : Moyennes des métriques par région ===
metrics_mean = (
    metrics_df.groupby("region")[["degree", "strength", "clustering", "betweenness"]]
    .mean()
    .reset_index()
)

# === Étape 3 : Boucle sur chaque métrique ===
for metric in ["degree", "strength", "clustering", "betweenness"]:
    # --- 3.1 Corrélations significatives pour cette métrique ---
    signif_metric = signif_corr[signif_corr["metric"] == metric].copy()
    signif_metric_sorted = signif_metric.sort_values(by="partial_r", ascending=False)
    
    corr_output = f"correlations_{metric}_significant_sorted.csv"
    signif_metric_sorted.to_csv(os.path.join(out_directory, corr_output), index=False)
    print(f"✅ {corr_output} créé ({len(signif_metric_sorted)} corrélations significatives).")
    
    # --- 3.2 Moyennes pour les régions significatives ---
    signif_regions = signif_metric_sorted["region"].unique()
    subset_mean = (
        metrics_mean[metrics_mean["region"].isin(signif_regions)]
        .loc[:, ["region", metric]]
        .rename(columns={metric: "mean_value"})
        .sort_values(by="mean_value", ascending=False)
    )
    
    mean_output = os.path.join(out_directory,f"{motor_score}_significant_{metric}_by_mean.csv")
    subset_mean.to_csv(mean_output, index=False)
    print(f"✅ {mean_output} créé ({len(subset_mean)} régions).")

print("🎉 Tous les fichiers par métrique ont été générés avec succès.")
