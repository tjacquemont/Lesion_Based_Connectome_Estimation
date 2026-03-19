#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Oct 23 14:47:15 2025

@author: thomas.jacquemont

Connectome analysis pipeline (MRtrix3 tck2connectome outputs → graph theory metrics → clinical correlations)

What it does
------------
• Loads one CSV connectome per subject (files like: connectome_{subject_id}_aff_nr_nodif_brain_to_template_B0_THROMBO_Mask_to_mni.csv).
• Builds a weighted graph (undirected) from each matrix.
• Optionally thresholds the matrix (proportional or absolute) and/or symmetrizes it.
• Computes global & nodal graph metrics (weighted where applicable), then aggregates nodal metrics to subject-level summaries.
• Merges metrics with your clinical CSV (must contain columns: 'numero', 'FM_imput_M3', 'FM_M3_J7_Max_Recovery_ratio').
• Runs correlations (Pearson & Spearman) between graph metrics and motor outcomes, with Benjamini–Hochberg FDR.
• Saves tidy CSVs

Dependencies
------------
Python ≥ 3.9, and these packages: pandas, numpy, networkx>=3.0, scipy, matplotlib (for optional plots).
Optional: python-louvain (community-louvain) for fast modularity on weighted graphs.

Install example:
    pip install pandas numpy networkx scipy matplotlib python-louvain

Quick start
-----------
1) Put all connectome CSVs into MATRICES_DIR. Keep the original filenames.
2) Set CLINICAL_CSV to your clinical spreadsheet path.
3) Adjust CONFIG below if needed (thresholding, distance transform, etc.).
4) Run:
    python connectome_analysis_pipeline.py --matrices_dir /path/to/connectomes \
        --clinical-csv /path/to/clinical.csv \
        --out-dir ./outputs

Outputs
-------
• subject_metrics.csv                    — one row per subject (global metrics + nodal summaries)
• correlations_FM_imput_M3.csv          — correlation table for FM_imput_M3
• correlations_FM_M3_J7_Max_Recovery_ratio.csv — correlation table for recovery ratio

Notes & assumptions
-------------------
• MRtrix tck2connectome typically yields symmetric, weighted matrices of streamline counts. We treat weights as connection *strength*. For path-based metrics we convert weights to *lengths* via 1/(w + eps).
• Disconnected graphs: path-length metrics are computed on the largest connected component; global efficiency uses harmonic mean of all finite pairwise distances.
• Thresholding: default keeps top 10% strongest edges (proportional). Set to 0 to disable.

"""
from __future__ import annotations
import argparse
import re
from pathlib import Path
from typing import Dict, Tuple, List
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
import networkx as nx
from scipy import stats
import statsmodels.api as sm
from mne.stats import fdr_correction


# ------------------------------
# Helpers
# ------------------------------

def load_node_labels(lut_path: Path) -> Dict[int, str]:
    lut = {}
    with open(lut_path, "r") as f:
        for line in f:
            if line.strip() and not line.startswith("#"):
                parts = line.split()
                try:
                    idx = int(parts[0])
                    label = parts[1]
                    lut[idx] = label
                except Exception:
                    continue
    # auto-fix: remove '???' and shift indices
    if 0 in lut and lut[0] == '???':
        del lut[0]
        lut = {k - 1: v for k, v in lut.items()}
    return lut


def parse_subject_id(filename: str, pattern: str) -> str:
    m = re.search(pattern, filename)
    if not m:
        raise ValueError(f"Filename does not match pattern: {filename}")
    return m.group("sid")


def load_matrix_csv(path: Path) -> np.ndarray:
    """Load a square connectivity matrix from CSV with/without headers."""
    try:
        arr = np.loadtxt(path, delimiter=",")
    except Exception:
        # try with pandas in case of headers
        df = pd.read_csv(path, header=None)
        arr = df.values
    np.fill_diagonal(arr, 0.0)
    return arr.astype(float)

def threshold_matrix(A: np.ndarray, absolute_threshold: float | None, proportional_threshold: float | None) -> np.ndarray:
    B = A.copy()
    if absolute_threshold is not None:
        B[B < absolute_threshold] = 0.0
    if proportional_threshold and proportional_threshold > 0:
        # keep top P% of *nonzero* weights (upper triangle if symmetric)
        triu = np.triu(B, k=1)
        nonzero = triu[triu > 0]
        if nonzero.size > 0:
            k = int(np.floor(proportional_threshold * nonzero.size))
            k = max(k, 1)
            thresh = np.partition(nonzero, -k)[-k]
            mask_keep = triu >= thresh
            # zero everything except mask_keep
            keep = np.zeros_like(B, dtype=bool)
            keep[np.triu_indices_from(B, 1)] = mask_keep[np.triu_indices_from(B, 1)]
            B = np.where(keep | keep.T, B, 0.0)
    return B


def to_graph(A: np.ndarray, binarize: bool) -> nx.Graph:
    G = nx.Graph()
    n = A.shape[0]
    G.add_nodes_from(range(n))
    rows, cols = np.where(np.triu(A, 1) > 0)
    weights = A[rows, cols]
    if binarize:
        weights = np.ones_like(weights)
    edges = [(int(i), int(j), float(w)) for i, j, w in zip(rows, cols, weights)]
    G.add_weighted_edges_from(edges, weight="weight")
    return G


def weight_to_length(w: float, add_epsilon: float, mode: str) -> float:
    if mode is None:
        return 1.0  # unweighted length
    if mode == "inv":
        return 1.0 / (w + add_epsilon)
    if mode == "neglog":
        return -np.log(w + add_epsilon)
    raise ValueError("length_transform must be in {'inv','neglog',None}")


def add_length_attribute(G: nx.Graph, add_epsilon: float, mode: str) -> None:
    for u, v, data in G.edges(data=True):
        w = data.get("weight", 1.0)
        data["length"] = float(weight_to_length(w, add_epsilon, mode))


def global_efficiency_weighted(G: nx.Graph, weight_key: str = "length") -> float:
    # Harmonic mean of shortest-path distances (Latora & Marchiori, using distance weights)
    n = G.number_of_nodes()
    if n <= 1:
        return float("nan")
    lengths = dict(nx.all_pairs_dijkstra_path_length(G, weight=weight_key))
    s = 0.0
    count = 0
    for i in G.nodes:
        for j in G.nodes:
            if i == j:
                continue
            dij = lengths.get(i, {}).get(j, np.inf)
            if np.isfinite(dij) and dij > 0:
                s += 1.0 / dij
                count += 1
    return s / count if count else float("nan")


def characteristic_path_length_lcc(G: nx.Graph, weight_key: str = "length") -> float:
    if G.number_of_edges() == 0:
        return float("nan")
    # largest connected component
    components = list(nx.connected_components(G))
    if not components:
        return float("nan")
    lcc_nodes = max(components, key=len)
    H = G.subgraph(lcc_nodes)
    try:
        return nx.average_shortest_path_length(H, weight=weight_key)
    except Exception:
        return float("nan")


def summarize(arr: np.ndarray) -> Dict[str, float]:
    arr = np.asarray(arr)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {"mean": np.nan}
    return {"mean": float(np.mean(arr))}


def compute_global_metrics_for_graph(G: nx.Graph, length_mode: str, add_epsilon: float) -> Dict[str, float | int]:
    metrics: Dict[str, float | int] = {}

    n = G.number_of_nodes()
    m = G.number_of_edges()

    # Density uses unweighted view
    if n > 1:
        metrics["density"] = nx.density(G)
    else:
        metrics["density"] = np.nan

    # Degree & strength (nodal)
    deg = np.array([d for _, d in G.degree()])
    stren = np.array([s for _, s in G.degree(weight="weight")])
    for name, arr in ("degree", deg), ("strength", stren):
        s = summarize(arr)
        for k, v in s.items():
            metrics[f"{name}_{k}"] = v

    # Clustering (weighted where possible)
    try:
        clust = nx.clustering(G, weight="weight")
        clust_vals = np.array(list(clust.values()))
        s = summarize(clust_vals)
        for k, v in s.items():
            metrics[f"clustering_{k}"] = v
    except Exception:
        metrics["clustering_mean"] = np.nan

    # Transitivity (unweighted global clustering)
    try:
        metrics["transitivity"] = nx.transitivity(G)
    except Exception:
        metrics["transitivity"] = np.nan

    # Prepare path-based metrics
    add_length_attribute(G, add_epsilon=add_epsilon, mode=length_mode)

    # Global efficiency (weighted distances)
    metrics["global_efficiency"] = global_efficiency_weighted(G, weight_key="length")

    # Characteristic path length on LCC
    metrics["charpath_length_lcc"] = characteristic_path_length_lcc(G, weight_key="length")

    # Degree assortativity (unweighted)
    try:
        metrics["degree_assortativity"] = nx.degree_assortativity_coefficient(G)
    except Exception:
        metrics["degree_assortativity"] = np.nan

    # Betweenness centrality (weighted by lengths)
    try:
        btw = nx.betweenness_centrality(G, weight="length", normalized=True)
        btw_vals = np.array(list(btw.values()))
        s = summarize(btw_vals)
        for k, v in s.items():
            metrics[f"betweenness_{k}"] = v
    except Exception:
        for k in ("mean","median","std","min","max"):
            metrics[f"betweenness_{k}"] = np.nan
            
    # small worldness
    try:
        metrics["small_world_sigma"] = nx.sigma(G, niter=10, nrand=10)
    except Exception:
        metrics["small_world_sigma"] = np.nan

    return metrics


def compute_nodal_metrics_for_graph(G: nx.Graph, add_epsilon: float, length_mode: str) -> pd.DataFrame:
    add_length_attribute(G, add_epsilon=add_epsilon, mode=length_mode)
    deg = dict(G.degree())
    stren = dict(G.degree(weight="weight"))
    clust = nx.clustering(G, weight="weight")
    btw = nx.betweenness_centrality(G, weight="length", normalized=True)

    df = pd.DataFrame({
        "node": list(G.nodes()),
        "degree": [deg[n] for n in G.nodes()],
        "strength": [stren[n] for n in G.nodes()],
        "clustering": [clust.get(n, np.nan) for n in G.nodes()],
        "betweenness": [btw.get(n, np.nan) for n in G.nodes()],
    })
    return df


def process_subject(f: Path, file_regex: str, lut: dict,
                    proportional_threshold: float | None,
                    absolute_threshold: float | None,
                    binarize: bool,
                    add_epsilon: float,
                    length_transform: str | None) -> tuple[str, dict, pd.DataFrame] | None:
    """Compute all metrics for one subject file. Returns (subject_id, global_metrics, nodal_df)."""
    try:
        sid = parse_subject_id(f.name, file_regex)
    except Exception:
        print(f"⚠️ Skipping file (regex fail): {f.name}")
        return None

    try:
        A = load_matrix_csv(f)
        if proportional_threshold or absolute_threshold:
            A = threshold_matrix(A, absolute_threshold, proportional_threshold)
        G = to_graph(A, binarize=binarize)
        
        # global metrics
        global_metrics = compute_global_metrics_for_graph(G, length_mode=length_transform, add_epsilon=add_epsilon)
        global_metrics["subject_id"] = sid
        
        # nodal metrics
        nodal_df = compute_nodal_metrics_for_graph(G, add_epsilon=add_epsilon, length_mode=length_transform)
        nodal_df["subject_id"] = sid
        nodal_df["region"] = nodal_df["node"].map(lut)
        return sid, global_metrics, nodal_df

    except Exception as e:
        print(f"❌ Error processing {f.name}: {e}")
        return None

# ------------------------------
# Correlations & FDR
# ------------------------------


def partial_spearman(x, y, covars):
    # Drop NaN rows from all variables
    mask_valid = np.isfinite(x) & np.isfinite(y) & np.all(np.isfinite(covars), axis=1)
    x = x[mask_valid]
    y = y[mask_valid]
    C = covars[mask_valid]

    if len(x) < 4:
        return np.nan, np.nan
    
    xr = stats.rankdata(x)
    yr = stats.rankdata(y)

    C = sm.add_constant(C)
    model_x = sm.OLS(xr, C).fit()
    model_y = sm.OLS(yr, C).fit()
    
#    r, p = stats.pearsonr(model_x.resid, model_y.resid)
    return r, p


def partial_global_correlations(df, y_col, metric_cols, covar_cols):
    C = df[covar_cols].values
    rows = []

    for x in metric_cols:
        if df[x].std(skipna=True) == 0:
            continue
        r, p = partial_spearman(df[x].values, df[y_col].values, C)
        rows.append({"metric": x, "partial_r": r, "partial_p": p})

    tbl = pd.DataFrame(rows)
    
    # FDR correction
    reject, qvals = fdr_correction(tbl["partial_p"].fillna(1.0).values, alpha=0.05)
    tbl["partial_q"] = qvals
    tbl["fdr_sig"] = reject
    
    # Bonferroni
    valid = np.isfinite(tbl["partial_p"])
    pvals = tbl.loc[valid, "partial_p"].values
    m = len(pvals)
    bonf_p = np.clip(pvals * m, 0, 1)
    reject = bonf_p <= 0.05

    tbl.loc[valid, "bonferroni_p"] = bonf_p
    tbl.loc[valid, "bonferroni_sig"] = reject

    return tbl.sort_values("partial_p")


def partial_nodal_correlations(df, y_col, metric_cols, covar_cols,region_col="region"):
    rows = []

    for region, g in df.groupby(region_col):
        C = g[covar_cols].values
        for metric in metric_cols:
            if metric not in g:
                continue
            if g[metric].std(skipna=True) == 0:
                continue

            r, p = partial_spearman(g[metric].values, g[y_col].values, C)
            rows.append({
                "region": region,
                "metric": metric,
                "partial_r": r,
                "partial_p": p,
                "n": int(g[metric].notna().sum()),
            })

    tbl = pd.DataFrame(rows)
    
    # FDR
    reject, qvals = fdr_correction(tbl["partial_p"].fillna(1.0).values, alpha=0.05)
    tbl["partial_q"] = qvals
    tbl["fdr_sig"] = reject
    
    # Bonferroni
    valid = np.isfinite(tbl["partial_p"])
    pvals = tbl.loc[valid, "partial_p"].values
    m = len(pvals)
    bonf_p = np.clip(pvals * m, 0, 1)
    reject = bonf_p <= 0.05

    tbl.loc[valid, "bonferroni_p"] = bonf_p
    tbl.loc[valid, "bonferroni_sig"] = reject
    
    return tbl.sort_values(["region", "partial_p"])

# ------------------------------
# Main run
# ------------------------------

def run(matrices_dir: Path, clinical_csv: Path, out_dir: Path, file_regex: str,
        proportional_threshold: float | None, absolute_threshold: float | None,
        binarize: bool, add_epsilon: float, length_transform: str | None, 
        ) -> None:

    out_dir.mkdir(parents=True, exist_ok=True)

    # Load clinical data
    outcome_cols = ["FM_J7", "FM_imput_M3", "FM_M3_J7_Max_Recovery_ratio", "ARAT_imput_M3"]
    covar_cols = ["Volume", "Age"]

    clin = pd.read_csv(clinical_csv)
    if "numero" not in clin.columns:
        raise ValueError("Clinical CSV must contain a 'numero' column for subject_id linkage.")
    for col in outcome_cols:
        if col not in clin.columns:
            raise ValueError(f"Clinical CSV missing required column: {col}")
    clin_sub = clin[["numero"] + outcome_cols + covar_cols].copy()

    # Iterate matrices
    lut = load_node_labels(Path("/network/iss/cenir/analyse/irm/users/thomas.jacquemont/PREP_AVC/Stroke_Connectomics/Data/Templates/Connectome_Computation/Node_file_with_brainstem/fs_default_with_brainstem.txt"))
    
    global_records = []
    nodal_records = []
    files = sorted(Path(matrices_dir).glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV matrices found in {matrices_dir}")

    # --- Parallel processing of subjects ---
    print(f"Launching parallel processing on {len(files)} connectome matrices...")
    global_records = []
    nodal_records = []

    with ProcessPoolExecutor(max_workers=20) as executor:
        futures = {
            executor.submit(
                process_subject, f, file_regex, lut,
                proportional_threshold, absolute_threshold,
                binarize, add_epsilon, length_transform
            ): f for f in files
        }

        for future in as_completed(futures):
            result = future.result()
            if result is None:
                continue
            sid, global_metrics, nodal_df = result
            global_records.append(global_metrics)
            nodal_records.append(nodal_df)
            print(f"✅ Done {sid}")

    print(f"Finished Topology Computation {len(global_records)} subjects.")

    if not global_records:
        raise RuntimeError("No matrices matched the expected filename pattern.")

    global_metrics_df = pd.DataFrame.from_records(global_records)
    sub_metrics_path = out_dir / "subjects_global_networks_metrics.csv"
    global_metrics_df.to_csv(sub_metrics_path, index=False)
    
    
    if not nodal_records:
        raise RuntimeError("No matrices matched the expected filename pattern.")
    nodal_metrics_df = pd.concat(nodal_records, ignore_index=True)
    nodal_metrics_df.to_csv(out_dir / "subjects_nodal_metrics.csv", index=False)


    # Correlations
    
    # Global
    metric_cols_global = [
        c for c in global_metrics_df.columns
        if c not in ["subject_id", "numero"] + outcome_cols + covar_cols
        ]
    df_global = clin_sub.merge(global_metrics_df, left_on="numero", right_on="subject_id", how="inner")    
    print(f'Number of analyzed patients : {df_global.shape[0]} ')
    if df_global.empty:
        raise RuntimeError("No subjects matched between clinical CSV ('numero') and connectome files.")

    # Nodal
    metric_cols_nodal = ["degree", "strength", "clustering", "betweenness"]
    df_nodal  = clin_sub.merge(nodal_metrics_df,  left_on="numero", right_on="subject_id", how="inner")
    
    for y in outcome_cols:
        print(f"\n📊 PARTIAL correlations for: {y}")

        tbl_glob = partial_global_correlations(df_global, y, metric_cols_global, covar_cols)
        tbl_glob.to_csv(out_dir / f"partial_global_correlations_{y}.csv", index=False)
        print(f"✅ Saved: partial_global_correlations_{y}.csv")
        
        tbl_nod = partial_nodal_correlations(df_nodal, y, metric_cols_nodal, covar_cols)
        tbl_nod.to_csv(out_dir / f"partial_nodal_correlations_{y}.csv", index=False)
        print(f"✅ Saved: partial_nodal_correlations_{y}.csv")
    
    print(f"Connectome Topography Analysis is DONE.")
    
    # Side analysis
    lateral_col = ["COTE_D"]  
    clin_sub = clin[["numero"] + outcome_cols + covar_cols + lateral_col].copy()
    df_global = clin_sub.merge(global_metrics_df, left_on="numero", right_on="subject_id", how="inner")    
    df_nodal  = clin_sub.merge(nodal_metrics_df,  left_on="numero", right_on="subject_id", how="inner")
    group_labels = {1: "RightStroke", 0: "LeftStroke"}

    for side_value, group_name in group_labels.items():
        print(f"\n🔎 Hemisphere-specific analysis: {group_name}")
        
        # Filtrer le groupe
        df_g = df_global[df_global["COTE_D"] == side_value].copy()
        df_n = df_nodal[df_nodal["COTE_D"] == side_value].copy()

        if df_g.shape[0] < 5:
            print(f"⚠️ Not enough subjects in {group_name}, skipping.")
            continue

        for y in outcome_cols:
            print(f"   → Running partial correlations for {y} nb patient : {df_g.shape[0]}")

            # GLOBAL
            tbl_glob = partial_global_correlations(df_g, y, metric_cols_global, covar_cols)
            tbl_glob.to_csv(out_dir / f"{group_name}_partial_global_correlations_{y}.csv", index=False)

            # NODAL
            tbl_nod = partial_nodal_correlations(df_n, y, metric_cols_nodal, covar_cols)
            tbl_nod.to_csv(out_dir / f"{group_name}_partial_nodal_correlations_{y}.csv", index=False)

    print(f"✅ Completed {group_name}")

###############################################################################
matrices_dir= Path('/network/iss/cenir/analyse/irm/users/thomas.jacquemont/PREP_AVC/Stroke_Connectomics/Data/Connectomes_matrix/All')
clinical_csv=Path('/network/iss/cenir/analyse/irm/users/thomas.jacquemont/PREP_AVC/DeepLearning_Motor_Prediction/PREP_Database/Base_PREP_Thomas.csv')
out_dir=Path("/network/iss/cenir/analyse/irm/users/thomas.jacquemont/PREP_AVC/Stroke_Connectomics/Results/Connectome_Topology_Analysis")
file_regex=r"connectome_(?P<sid>.+?)_aff_.*\.csv$"
proportional_threshold=0    # e.g. 0.10 to drop the 10% weaker eges. Set 0 to disable 
absolute_threshold=None     # e.g., 5.0 to drop edges with w < 5 (applied before proportional)
binarize=False              # if True, set retained edges to 1
add_epsilon=1e-6            # to avoid divide-by-zero in length transform
length_transform="inv"      # how to turn strength into distance: {'inv', 'neglog', None}

run(matrices_dir, clinical_csv, out_dir, file_regex, proportional_threshold, 
    absolute_threshold, binarize, add_epsilon, length_transform)