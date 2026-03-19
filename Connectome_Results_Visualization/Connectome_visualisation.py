#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Nov  6 13:57:10 2025

@author: thomas.jacquemont
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from nilearn import plotting, datasets
import nibabel.freesurfer as fs

import matplotlib.colors as mcolors
colors = [
    (0.230, 0.299, 0.754),  # bleu
    (0.83, 0.83, 0.83),     # gris clair (zéro)
    (0.706, 0.016, 0.150)   # rouge
]
custom_cmap = mcolors.LinearSegmentedColormap.from_list("blue_gray_red", colors, N=256)
vmin, vmax = -0.3, 0.3


# === Paramètres ===
#motor_score = 'FM_J7'
motor_score = 'FM_M3_J7_Max_Recovery_ratio'
csv_path = f"/home/thomas.jacquemont/cenir_thomas.jacquemont/PREP_AVC/Stroke_Connectomics/Results/Connectome_Topology_Analysis/Whole/partial_nodal_correlations_{motor_score}.csv" 
lut_path = "/home/thomas.jacquemont/cenir_thomas.jacquemont/PREP_AVC/Stroke_Connectomics/Data/Templates/fs_default_with_brainstem.txt"
output_dir = '/home/thomas.jacquemont/cenir_thomas.jacquemont/PREP_AVC/Stroke_Connectomics/Results/Connectome_Topology_Analysis'

# === 1. Charger la table de correspondance (LUT) ===
lut = pd.read_csv(
    lut_path, 
    sep=r"\s+", 
    comment="#", 
    header=None, 
    usecols=[1, 2], 
    names=["region_code", "region_fs"]
)
# ============================================================
# === Localisation automatique des fichiers .annot ===
# ============================================================

lh_annot, rh_annot = '/home/thomas.jacquemont/freesurfer/subjects/fsaverage/label/lh.aparc.annot', '/home/thomas.jacquemont/freesurfer/subjects/fsaverage/label/rh.aparc.annot'

# ============================================================
# === Chargement des annotations FreeSurfer ===
# ============================================================
labels_lh, ctab_lh, names_lh = fs.read_annot(lh_annot)
labels_rh, ctab_rh, names_rh = fs.read_annot(rh_annot)

names_lh = [n.decode("utf-8") if isinstance(n, bytes) else n for n in names_lh]
names_rh = [n.decode("utf-8") if isinstance(n, bytes) else n for n in names_rh]

# ============================================================
# === Charger LUT (mapping codes -> ctx-lh/rh-noms) ===
# ============================================================
lut = pd.read_csv(
    lut_path, sep=r"\s+", comment="#", header=None,
    usecols=[1, 2], names=["region_code", "region_fs"]
)

# ============================================================
# === Charger le CSV de résultats ===
# ============================================================
df = pd.read_csv(csv_path)
df = df.merge(lut, left_on="region", right_on="region_code", how="left")

# ============================================================
# === Charger fsaverage (géométrie) ===
# ============================================================
fsaverage = datasets.fetch_surf_fsaverage(mesh='fsaverage')

# ============================================================
# === Boucle sur chaque métrique ===
# ============================================================
for metric in df["metric"].unique():
    df_m = df[df["metric"] == metric]
    df_sig = df_m[df_m["fdr_sig"] == True]

    lh_map = np.zeros_like(labels_lh, dtype=float)
    rh_map = np.zeros_like(labels_rh, dtype=float)
    
    df_sig["hemi"] = df_sig["region_fs"].str.extract(r"ctx-(lh|rh)-")  # 'lh' ou 'rh'
    df_sig["region_clean"] = (df_sig["region_fs"].str.replace("ctx-lh-", "", regex=False)
                                                  .str.replace("ctx-rh-", "", regex=False))


    for _, row in df_sig.iterrows():
        hemi = row["hemi"]
        region = row["region_clean"]
        value = row["partial_r"]

        if pd.isna(region) or pd.isna(hemi):
            continue

        if hemi == "lh" and region in names_lh:
            idx = names_lh.index(region)
            lh_map[labels_lh == idx] = value
        elif hemi == "rh" and region in names_rh:
            idx = names_rh.index(region)
            rh_map[labels_rh == idx] = value
    
    print(f"\n==> {metric}")
    print(f"Nombre de régions significatives : {len(df_sig)}")
    print(f"Min/Max valeurs : {np.nanmin(lh_map):.3f} / {np.nanmax(lh_map):.3f} (LH)")
    print(f"Min/Max valeurs : {np.nanmin(rh_map):.3f} / {np.nanmax(rh_map):.3f} (RH)")

    # ========================================================
    # === Visualisation & sauvegarde ===
    # ========================================================
    # Masquer les régions non significatives
    lh_map_masked = np.ma.masked_equal(lh_map, 0)
    rh_map_masked = np.ma.masked_equal(rh_map, 0)
    
    title = f"{motor_score} {metric}"
    
    # ======= Visualisation LH =======
    fig_l = plotting.plot_surf_stat_map(
        fsaverage["infl_left"], lh_map_masked, hemi="left",
        cmap=custom_cmap, colorbar=True, bg_map=fsaverage["sulc_left"],
        title=title, bg_on_data=True, darkness=0.5,
        vmin=vmin, vmax=vmax, symmetric_cbar=True
        )
    fig_l.savefig(os.path.join(output_dir, f"{motor_score}_{metric}_LH.png"), dpi=300)

    # ======= Visualisation RH =======
    fig_r = plotting.plot_surf_stat_map(
        fsaverage["infl_right"], rh_map_masked, hemi="right",
        cmap=custom_cmap, colorbar=True, bg_map=fsaverage["sulc_right"],
        title=title, bg_on_data=True, darkness=0.5,
        vmin=vmin, vmax=vmax, symmetric_cbar=True
        )
    fig_r.savefig(os.path.join(output_dir, f"{motor_score}_{metric}_RH.png"), dpi=300)

    plt.close('all')
    print(f"✅ Figures sauvegardées pour {metric}")