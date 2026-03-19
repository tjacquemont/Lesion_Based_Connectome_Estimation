#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Jan 13 10:39:09 2026

@author: thomas.jacquemont
"""

import os, re, glob
import numpy as np
import pandas as pd
import umap
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

CONNECTOME_DIR = "/home/thomas.jacquemont/cenir_thomas.jacquemont/PREP_AVC/Stroke_Connectomics/Data/Connectomes_matrix/All"
DATABASE_PATH = "/home/thomas.jacquemont/cenir_thomas.jacquemont/PREP_AVC/DeepLearning_Motor_Prediction/PREP_Database/Base_PREP_Thomas.csv"

pattern = os.path.join(CONNECTOME_DIR, "connectome_*_aff_nr_nodif_brain_to_template_B0_THROMBO_Mask_to_mni.csv")
files = glob.glob(pattern)

def extract_subject_id(path):
    # récupère ce qu’il y a entre "connectome_" et "_aff_nr..."
    m = re.search(r"connectome_(.+?)_aff_nr_nodif_brain_to_template_B0_THROMBO_Mask_to_mni\.csv$", os.path.basename(path))
    return m.group(1) if m else None

def load_connectome(path):
    mat = pd.read_csv(path, header=None).values
    return mat

def vectorize_connectome(mat, use_upper=True, drop_diag=True):
    if use_upper:
        k = 1 if drop_diag else 0
        idx = np.triu_indices_from(mat, k=k)
        return mat[idx]
    else:
        return mat.ravel()

def preprocess_connectome(mat, eps=1e-8):
    mat = mat.copy()

    # 1. retirer la diagonale
    np.fill_diagonal(mat, 0)

    # 2. log-transform
    mat = np.log1p(mat)

    # 3. normalisation par la somme totale
    mat = mat / (np.sum(mat) + eps)

    return mat


def vectorize_connectome(mat):
    idx = np.triu_indices_from(mat, k=1)
    return mat[idx]

########## LOADING CONNECTOMES ####################
rows = []
for f in files:
    sid = extract_subject_id(f)
    if sid is None:
        continue
    mat = load_connectome(f)
    rows.append((sid, mat))

connectomes = dict(rows)

print(f"{len(connectomes)} connectomes chargés.")

df = pd.read_csv(DATABASE_PATH)
available_ids = sorted(set(df['numero']).intersection(connectomes.keys()))

df_ml = df[df["numero"].isin(available_ids)].copy()
df_ml = df_ml.dropna(subset=["FM_J7", "FM_M3_J7_Max_Recovery_ratio"])

final_ids = df_ml["numero"].tolist()

X = np.vstack([
    vectorize_connectome(preprocess_connectome(connectomes[sid]))
    for sid in final_ids
])

y_severity = df_ml["FM_J7"].to_numpy()
y_recovery = df_ml["FM_M3_J7_Max_Recovery_ratio"].to_numpy()

print("X shape:", X.shape, "n_subjects:", len(final_ids))

################## SEVERITY DEFINITION #######################""

SEVERE_THRESHOLD = 0.5
y_recovery_bin = (y_recovery > SEVERE_THRESHOLD).astype(int) 

for i in range(49):    
    reducer = umap.UMAP(
        n_components=3,
        n_neighbors=i+2,       
        min_dist=0.1,
        metric="euclidean",
        random_state=42
    )
    
    X_umap = reducer.fit_transform(X)
    
    fig = plt.figure(figsize=(7,6))
    ax = fig.add_subplot(111, projection="3d")

    sc = ax.scatter(
        X_umap[:,0],
        X_umap[:,1],
        X_umap[:,2],
        c=y_recovery_bin,
        cmap="viridis",
        s=40
        )

    ax.set_xlabel("UMAP-1")
    ax.set_ylabel("UMAP-2")
    ax.set_zlabel("UMAP-3")
    ax.set_title("3D UMAP of structural connectomes")

    plt.colorbar(sc, label="FM_J7")
    plt.tight_layout()
    plt.show()