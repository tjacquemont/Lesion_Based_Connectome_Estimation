#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pipeline non supervisée pour connectomes aigus + lien avec la récupération motrice (FM, ARAT)
Auteur: (à compléter)
Usage:
  python pipeline_connectome_unsupervised.py --data_dir /chemin/vers/dossier_connectomes \
                                             --clinical_csv /chemin/vers/clinique.csv \
                                             --output_dir ./resultats \
                                             --min_k 2 --max_k 8 \
                                             --pca_var 0.80 \
                                             [--id_regex "connectome_(?P<sid>[^_]+).*\.csv$"]

Hypothèses:
- Matrices 86x86 CSV, même ordre de régions (aparc_aseg + 2 ROI hemi Moelle).
- Fichiers nommés "connectome_{subject_id}_*.csv" (par défaut, id_regex extrait {sid}).
- CSV clinique contient:
    'numero' (identifiant sujet compatible avec {subject_id}),
    'Age', 'Volume', 'FM_imput_M3', 'ARAT_imput_M3'.
"""
import re
import sys
import glob
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score
from sklearn.metrics import adjusted_rand_score
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf

SEED = 42
rng = np.random.RandomState(SEED)

def read_matrix_csv(path):
    df = pd.read_csv(path, header=None)
    arr = df.values.astype(float)
    if arr.shape[0] != arr.shape[1]:
        raise ValueError(f"Matrix is not square: {path} with shape {arr.shape}")
    return arr

def upper_triangular_vector(arr):
    # Exclut la diagonale
    iu = np.triu_indices_from(arr, k=1)
    return arr[iu]

def extract_sid(filename, pattern):
    m = re.search(pattern, filename)
    if not m or 'sid' not in m.groupdict():
        raise ValueError(f"Impossible d'extraire subject_id avec id_regex={pattern} depuis {filename}")
    return str(m.group('sid'))

def load_connectomes(data_dir, id_regex):
    paths = sorted(glob.glob(str(Path(data_dir) / "connectome_*.csv")))
    if len(paths) == 0:
        raise FileNotFoundError(f"Aucun fichier 'connectome_*.csv' trouvé dans {data_dir}")
    X_list, sids, mat_shape = [], [], None
    for p in paths:
        sid = extract_sid(Path(p).name, id_regex)
        mat = read_matrix_csv(p)
        if mat_shape is None:
            mat_shape = mat.shape
        elif mat.shape != mat_shape:
            raise ValueError(f"Dimensions incohérentes: {p} a {mat.shape}, attendu {mat_shape}")
        vec = upper_triangular_vector(mat)
        X_list.append(vec)
        sids.append(sid)
    X = np.vstack(X_list)  # n_subjects x n_edges
    return X, sids, mat_shape

def run_pca(Xz, pca_var):
    pca = PCA(n_components=pca_var, svd_solver='full', random_state=SEED)
    Z = pca.fit_transform(Xz)
    return pca, Z

def choose_k(Z, kmin, kmax):
    k_values, sil_scores = [], []
    for k in range(kmin, kmax+1):
        if Z.shape[0] <= k:
            continue
        gmm = GaussianMixture(n_components=k, covariance_type='full', random_state=SEED)
        labels = gmm.fit_predict(Z)
        s = silhouette_score(Z, labels)
        k_values.append(k)
        sil_scores.append(s)
    if len(sil_scores) == 0:
        raise RuntimeError("Silhouette non calculable: nombre de sujets trop faible.")
    best_k = int(k_values[int(np.argmax(sil_scores))])
    return best_k, k_values, sil_scores

def fit_gmm(Z, k):
    gmm = GaussianMixture(n_components=k, covariance_type='full', random_state=SEED)
    labels = gmm.fit_predict(Z)
    return gmm, labels

def ancova_and_save(df, out_prefix, outcome):
    # outcome ~ C(cluster) + Age + Volume
    df = df.copy()
    df['cluster'] = df['cluster'].astype('category')
    formula = f"{outcome} ~ C(cluster) + Age + Volume"
    model = smf.ols(formula, data=df).fit()
    with open(out_prefix + f"_{outcome}_OLS_summary.txt", "w", encoding="utf-8") as f:
        f.write(model.summary().as_text())
    return model

###############################################
data_dir = '/home/thomas.jacquemont/cenir_thomas.jacquemont/PREP_AVC/Stroke_Connectomics/Data/Connectomes_matrix/All'
clinical_csv = '/home/thomas.jacquemont/cenir_thomas.jacquemont/PREP_AVC/DeepLearning_Motor_Prediction/PREP_Database/Base_PREP_Thomas.csv'
output_dir = '/home/thomas.jacquemont/cenir_thomas.jacquemont/PREP_AVC/Stroke_Connectomics/Results/Connectome_Unsupervised_Learning'
id_regex = "connectome_(?P<sid>[^_]+).*\.csv$"
pca_var = 0.9
min_k, max_k = 2, 15

out_dir = Path(output_dir)
out_dir.mkdir(parents=True, exist_ok=True)

outcomes = ['FM_J7', 'FM_imput_M3', 'FM_M3_J7_Max_Recovery_ratio', 'ARAT_imput_M3']

# 1) Charger connectomes
print("Chargement des connectomes...")
X, sids, mat_shape = load_connectomes(data_dir, id_regex)
n_subj, n_edges = X.shape
print(f"Subjects: {n_subj} | Edges/features: {n_edges} | Matrix shape: {mat_shape}")

# 2) Charger CSV clinique
clin = pd.read_csv(clinical_csv)
# Harmoniser types pour la jointure
clin['numero'] = clin['numero'].astype(str)
dfX = pd.DataFrame({'numero': [str(s) for s in sids]})

# 3) Standardisation
scaler = StandardScaler()
Xz = scaler.fit_transform(X)

# 4) PCA
pca, Z = run_pca(Xz, pca_var)
np.save(out_dir / "pca_components.npy", pca.components_)
np.save(out_dir / "pca_explained_variance_ratio.npy", pca.explained_variance_ratio_)

# 5) Choix de k par silhouette
best_k, k_values, sil_scores = choose_k(Z, min_k, max_k)
print(f"Meilleur k (silhouette): {best_k}")

# Sauvegarde courbe silhouette
plt.figure()
plt.plot(k_values, sil_scores, marker='o')
plt.xlabel("k")
plt.ylabel("Silhouette moyenne")
plt.title("Choix de k par silhouette (GMM sur scores PCA)")
plt.grid(True)
plt.tight_layout()
plt.savefig(out_dir / "silhouette_vs_k.png", dpi=150)
plt.close()

# 6) Clustering final
gmm, labels = fit_gmm(Z, best_k)

# 7) Fusion clinique
df = dfX.copy()
df['cluster'] = labels
df = df.merge(clin, on='numero', how='left')

# 8) Scatter PCA 2D
plt.figure()
if Z.shape[1] >= 2:
    # Couleurs implicites par cluster via matplotlib
    for c in sorted(np.unique(labels)):
        idx = np.where(labels == c)[0]
        plt.scatter(Z[idx, 0], Z[idx, 1], label=f"cluster {c}", alpha=0.8)
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.title("Projection PCA (2D) - clusters GMM")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_dir / "pca_scatter_clusters.png", dpi=150)
    plt.close()

    # 9) Sauvegardes
    assign_path = out_dir / "cluster_assignments.csv"
    df[['numero','cluster']].to_csv(assign_path, index=False)

    # 10) ANCOVA
    models = {}
    for y in outcomes:
        try:
            model = ancova_and_save(df.dropna(subset=[y, 'Age', 'Volume']), str(out_dir / "ancova"), y)
            models[y] = model
        except Exception as e:
            print(f"Échec OLS pour {y}: {e}")

# 11) Rapport synthétique
report = []
report.append("# Rapport non supervisé connectomes\n")
report.append(f"- Nombre de sujets: {n_subj}\n")
report.append(f"- Taille matrices: {mat_shape}\n")
report.append(f"- Features (arêtes): {n_edges}\n")
report.append(f"- Variance PCA conservée: {pca_var}\n")
report.append(f"- k testé: {k_values}\n")
report.append(f"- k retenu (silhouette): {best_k}\n")
report.append("\n## Fichiers produits\n")
report.append(f"- silhouette_vs_k.png\n")
if Z.shape[1] >= 2:
    report.append(f"- pca_scatter_clusters.png\n")
report.append(f"- cluster_assignments.csv\n")
if models:
    for y in models:
        report.append(f"- ancova_{y}_OLS_summary.txt\n")

with open(out_dir / "README_RESULTATS.md", "w", encoding="utf-8") as f:
    f.write("\n".join(report))

print("\nTerminé. Résultats dans:", out_dir)