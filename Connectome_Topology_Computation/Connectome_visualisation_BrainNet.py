#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Nov 17 15:23:34 2025

@author: thomas.jacquemont
"""

import numpy as np
import nibabel as nib
import pandas as pd
import os
import re

# ---------------------------------------------------------------
# INPUTS 
# ---------------------------------------------------------------

without_BG = True 

motor_score = "FM_J7" 
#motor_score = 'FM_M3_J7_Max_Recovery_ratio'
correlation_csv = f"/home/thomas.jacquemont/cenir_thomas.jacquemont/PREP_AVC/Stroke_Connectomics/Results/Connectome_Topology_Analysis/Whole/partial_nodal_correlations_{motor_score}.csv"
out_dir = '/home/thomas.jacquemont/BrainNet'
mif_nii = "/home/thomas.jacquemont/cenir_thomas.jacquemont/PREP_AVC/Stroke_Connectomics/Article/FIgures/Figure_3-Significant_Nodes_Metrics/BrainNet/fs_aparc_aseg_nodes_with_brainstem.nii.gz"
mapping_csv = "/home/thomas.jacquemont/cenir_thomas.jacquemont/PREP_AVC/Stroke_Connectomics/Article/FIgures/Figure_3-Significant_Nodes_Metrics/BrainNet/Abbreviation_Structure_Correspondance.csv"

alpha = 0.05   # seuil FDR

BG_PATTERNS = ["CER", "TH", "CA", "PU", "PA", "AC", "SpC"]

# ---------------------------------------------------------------
# LOAD NIFTI PARCELLATION
# ---------------------------------------------------------------
nii = nib.load(mif_nii)
data = nii.get_fdata()
aff = nii.affine

# ---------------------------------------------------------------
# LOAD CORRELATION CSV
# ---------------------------------------------------------------
corr = pd.read_csv(correlation_csv)

# Liste des métriques à traiter
metrics = corr["metric"].unique()

print(f"Metrics found: {metrics}")

# ---------------------------------------------------------------
# LOAD MAPPING (label_id → Abbreviation)
# ---------------------------------------------------------------
map_df = pd.read_csv(mapping_csv)
abbr = map_df["abbrev_region"].values

# ---------------------------------------------------------------
# PRECOMPUTE CENTERS OF MASS FOR LABELS 1–86
# ---------------------------------------------------------------
coords = np.zeros((86, 3)) * np.nan

for label in range(1, 87):
    mask = (data == label)
    if not np.any(mask):
        continue
    ijk = np.array(np.nonzero(mask)).T
    ijk_h = np.column_stack((ijk, np.ones(len(ijk))))
    mni = ijk_h @ aff.T
    coords[label - 1] = mni[:, :3].mean(axis=0)

# ---------------------------------------------------------------
# PROCESS EACH METRIC SEPARATELY
# ---------------------------------------------------------------
def filter_BG(abbrev_array, idx_array):
    """Remove cerebellum & BG structures based on suffix after 'I.' / 'C.' etc."""
    keep = []
    for idx in idx_array:
        label = abbrev_array[idx]
        core = label.split('.')[-1]  
        if core in BG_PATTERNS:
            continue
        keep.append(idx)
    return np.array(keep, dtype=int)


for metric in metrics:
    print(f"\n--- Processing metric: {metric} ---")
    
    df = corr[corr["metric"] == metric]

    rho = np.zeros(86) * np.nan
    pval = np.zeros(86) * np.nan
    
    for i, a in enumerate(abbr):
        row = df[df['region'] == a]
        if len(row) == 1:
            rho[i]  = row['partial_r'].values[0]
            pval[i] = row['partial_q'].values[0]
        else:
            print(f"[WARNING] Region {a} missing for metric '{metric}'")

    sig_idx = np.where(pval < alpha)[0]
    print(f"  significant regions: {len(sig_idx)}")
    
    if without_BG:
        out_file = os.path.join(out_dir, f"BrainNet_{motor_score}_{metric}_without_BG.node")
        sig_idx = filter_BG(abbr, sig_idx)
        print(f"  significant regions AFTER BG-removal: {len(sig_idx)}")
    else:
        out_file = os.path.join(out_dir, f"BrainNet_{motor_score}_{metric}.node")

    if len(sig_idx) == 0:
        print("  → no significant nodes, skipping")
        continue

    sizes  = np.abs(rho[sig_idx]) * 10
    colors = np.sign(rho[sig_idx])
    labels = abbr[sig_idx]  # abréviations correspondantes
    labels = labels.reshape(-1, 1)
    labels = np.array([[lab[0].replace('L.','I.').replace('R.','C.')] for lab in labels])
    node_mat = np.column_stack((coords[sig_idx], colors, sizes, labels))

    np.savetxt(out_file, node_mat, fmt="%s", delimiter="\t")

    print(f"  → written: {out_file}")

print("\nAll metrics processed.")
