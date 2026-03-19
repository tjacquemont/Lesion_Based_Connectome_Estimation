#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Nov 13 16:26:21 2025

@author: thomas.jacquemont
"""

import numpy as np
import pandas as pd
import nibabel.freesurfer.io as fsio
from nilearn import plotting, surface
import os
import matplotlib.pyplot as plt

# -----------------------------
# CONFIGURATION
# -----------------------------
subjects_dir = os.environ["SUBJECTS_DIR"]
subject = "fsaverage"
metric = "degree"
MOTOR_SCORE = "FM_J7"  # ex : FM_M3_J7_Max_Recovery_ratio
RESULT_CSV = f'/home/thomas.jacquemont/cenir_thomas.jacquemont/PREP_AVC/Stroke_Connectomics/Results/Connectome_Topology_Analysis/Whole/partial_nodal_correlations_{MOTOR_SCORE}.csv'
CORRESPONDANCE_CSV = "/home/thomas.jacquemont/cenir_thomas.jacquemont/PREP_AVC/Stroke_Connectomics/Data/Templates/Abbreviation_Structure_Correspondance.csv"
OUTPUT_DIR = "/home/thomas.jacquemont/cenir_thomas.jacquemont/PREP_AVC/Stroke_Connectomics/Article/FIgures/Figure_3-Significant_Nodes_Metrics"

# -----------------------------
# CHARGER LES DONNÉES
# -----------------------------
df = pd.read_csv(RESULT_CSV)
corresp = pd.read_csv(CORRESPONDANCE_CSV)

# Garder uniquement les structures corticales
corresp = corresp[corresp["suggested_label"].str.startswith("ctx-")]

# Associer les abréviations aux labels FreeSurfer
df = df.merge(corresp, left_on="region", right_on="abbrev_region", how="left")

# -----------------------------
# BOUCLE SUR LES MÉTRIQUES
# -----------------------------
metrics = df["metric"].unique()

for metric in metrics:
    print(f"\n--- {metric} ---")

    df_metric = df[df["metric"] == metric]

    # Charger les annotations FreeSurfer
    labels_lh, ctab_lh, names_lh = fsio.read_annot(os.path.join(subjects_dir, subject, "label", "lh.aparc.annot"))
    labels_rh, ctab_rh, names_rh = fsio.read_annot(os.path.join(subjects_dir, subject, "label", "rh.aparc.annot"))

    names_lh = [n.decode("utf-8") for n in names_lh]
    names_rh = [n.decode("utf-8") for n in names_rh]

    # Initialiser les surfaces
    surf_lh = np.zeros_like(labels_lh, dtype=float)
    surf_rh = np.zeros_like(labels_rh, dtype=float)

    sig_labels_lh = []
    sig_labels_rh = []

    # Remplir les valeurs par aire
    for _, row in df_metric.iterrows():
        fs_label = row["suggested_label"]
        r = row["partial_r"]
        sig = row["fdr_sig"]

        if isinstance(fs_label, str) and fs_label.startswith("ctx-"):
            val = r if sig else 0
            if fs_label.startswith("ctx-lh-"):
                reg = fs_label.replace("ctx-lh-", "")
                if reg in names_lh:
                    idx = names_lh.index(reg)
                    surf_lh[labels_lh == idx] = val
                    if sig:
                        sig_labels_lh.append(idx)
            elif fs_label.startswith("ctx-rh-"):
                reg = fs_label.replace("ctx-rh-", "")
                if reg in names_rh:
                    idx = names_rh.index(reg)
                    surf_rh[labels_rh == idx] = val
                    if sig:
                        sig_labels_rh.append(idx)

    # Charger les surfaces FreeSurfer
    mesh_lh = surface.load_surf_mesh(os.path.join(subjects_dir, subject, "surf", "lh.inflated"))
    mesh_rh = surface.load_surf_mesh(os.path.join(subjects_dir, subject, "surf", "rh.inflated"))
    sulc_lh = os.path.join(subjects_dir, subject, "surf", "lh.sulc")
    sulc_rh = os.path.join(subjects_dir, subject, "surf", "rh.sulc")

    # -----------------------------
    # CRÉER FIGURE CÔTE À CÔTE
    # -----------------------------
    fig, axes = plt.subplots(1, 2, figsize=(10, 5), subplot_kw={"projection": "3d"})

    # Hémisphère gauche
    plotting.plot_surf_stat_map(
        surf_mesh=mesh_lh,
        stat_map=surf_lh,
        bg_map=sulc_lh,
        hemi="left",
        cmap="bwr",
        colorbar=False,
        vmin=-0.3,
        vmax=0.3,
        threshold=0,
        bg_on_data=True,
        darkness=0.5,
        axes=axes[0],
        title=f"{metric} (LH)",
    )

    if len(sig_labels_lh) > 0:
        plotting.plot_surf_contours(
            surf_mesh=mesh_lh,
            roi_map=labels_lh,
            levels=np.unique(sig_labels_lh),
            colors=["black"] * len(np.unique(sig_labels_lh)),
            linewidths=0.4,
            axes=axes[0],
        )

    # Hémisphère droit
    plotting.plot_surf_stat_map(
        surf_mesh=mesh_rh,
        stat_map=surf_rh,
        bg_map=sulc_rh,
        hemi="right",
        cmap="bwr",
        colorbar=True,
        vmin=-0.3,
        vmax=0.3,
        threshold=0,
        bg_on_data=True,
        darkness=0.5,
        axes=axes[1],
        title=f"{metric} (RH)",
    )

    if len(sig_labels_rh) > 0:
        plotting.plot_surf_contours(
            surf_mesh=mesh_rh,
            roi_map=labels_rh,
            levels=np.unique(sig_labels_rh),
            colors=["black"] * len(np.unique(sig_labels_rh)),
            linewidths=0.4,
            axes=axes[1],
        )

    # Sauvegarde
    output_file = os.path.join(OUTPUT_DIR, f"{metric}_LH_RH_surf.png")
    plt.savefig(output_file, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"✅ Saved figure: {output_file}")

print("\nAll figures saved successfully.")