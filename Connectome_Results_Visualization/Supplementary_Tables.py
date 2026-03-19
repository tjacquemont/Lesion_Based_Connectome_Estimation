#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import pandas as pd
import re
import os

# --- 1) PARAMÈTRES ------------------------------------------------------------
MOTOR_SCORES = ["FM_J7", "FM_M3_J7_Max_Recovery_ratio"]
RESULTS_CSV_TEMPLATE = (
    "/home/thomas.jacquemont/cenir_thomas.jacquemont/PREP_AVC/"
    "Stroke_Connectomics/Results/Connectome_Topology_Analysis/Whole/"
    "partial_nodal_correlations_{MOTOR_SCORE}.csv"
)
MAPPING_CSV = "/home/thomas.jacquemont/cenir_thomas.jacquemont/PREP_AVC/"
MAPPING_CSV += "Stroke_Connectomics/Data/Templates/Abbreviation_Structure_Correspondance.csv"

OUT_DIR = "/home/thomas.jacquemont/cenir_thomas.jacquemont/PREP_AVC/"
OUT_DIR += "Stroke_Connectomics/Article/Supplementary_Tables"

DECIMALS = 4
LESION_SIDE = "left"   # Spécifique à ton étude AVC


# --- 2) DICTIONNAIRE DK -> Yeo7 ------------------------------------------------
DK_TO_YEO7 = {
    # Visual
    "cuneus": "Visual",
    "lateraloccipital": "Visual",
    "lingual": "Visual",
    "pericalcarine": "Visual",

    # Somatomotor
    "precentral": "Somatomotor",
    "postcentral": "Somatomotor",
    "paracentral": "Somatomotor",
    "cord" : "Somatomotor",
    "cerebellum-cortex" : "Somatomotor",

    # Limbic
    "entorhinal": "Limbic",
    "parahippocampal": "Limbic",
    "temporalpole": "Limbic",
    "medialorbitofrontal": "Limbic",
    "lateralorbitofrontal": "Limbic",

    # Dorsal Attention
    "superiorparietal": "Dorsal Attention",
    "inferiorparietal": "Dorsal Attention",
    "supramarginal": "Dorsal Attention",

    # Ventral Attention
    "parsopercularis": "Ventral Attention",
    "parstriangularis": "Ventral Attention",
    "rostralanteriorcingulate": "Ventral Attention",
    "caudalanteriorcingulate": "Ventral Attention",
    "isthmuscingulate": "Ventral Attention",
    "insula": "Ventral Attention",

    # Control
    "caudalmiddlefrontal": "Control",
    "rostralmiddlefrontal": "Control",
    "parsorbitalis": "Control",
    "superiorfrontal": "Control",

    # Default Mode
    "bankssts": "Default Mode",
    "middletemporal": "Default Mode",
    "inferiortemporal": "Default Mode",
    "posteriorcingulate": "Default Mode",
    "fusiform": "Default Mode",
    "precuneus": "Control",
    
    # Basal Ganglia
    "pallidum" : "Basal Ganglia",
    "caudate" : "Basal Ganglia",
    "thalamus" : "Basal Ganglia",
    "putamen" : "Basal Ganglia",
    
    "area" : "Basal Ganglia/Limbic"
}


# --- 3) FONCTIONS UTILES -------------------------------------------------------
def clean_region_name(region):
    r = region.replace("ctx-lh-", "")
    r = r.replace("ctx-rh-", "")
    r = r.replace("LEFT-", "")
    r = r.replace("RIGHT-", "")
    return r


def hemisphere_label(region, lesion="left"):
    """
    Détermine IPSI / CONTRA pour cortex + structures sous-corticales.
    """
    r = region.lower()

    # Cortical FreeSurfer
    if r.startswith("ctx-lh"):
        hemi = "left"
    elif r.startswith("ctx-rh"):
        hemi = "right"

    # Sous-cortical, cervelet, moelle...
    elif r.startswith("left-"):
        hemi = "left"
    elif r.startswith("right-"):
        hemi = "right"
    else:
        return "Unknown"

    # IPSI / CONTRA selon côté de la lésion
    if lesion == "left":
        return "IPSI" if hemi == "left" else "CONTRA"
    else:
        return "IPSI" if hemi == "right" else "CONTRA"


def extract_dk_label(region):
    """
    Extrait le label DK (postcentral, fusiform, precuneus, etc.)
    Compatible cortex + sous-cortical.
    """
    r = region.lower()

    # Cortex FreeSurfer
    if r.startswith("ctx-"):
        return r.split("-")[-1]

    # LEFT-Caudate -> caudate
    if "-" in r:
        return r.split("-")[-1]

    return r


def yeo7_network(dk_label):
    """
    Retourne le réseau Yeo7, sinon Unknown.
    """
    return DK_TO_YEO7.get(dk_label.lower(), "Unknown")


# --- 4) CHARGER LE MAPPING -----------------------------------------------------
print("📘 Chargement du mapping régions…")
mapping = pd.read_csv(MAPPING_CSV)
mapping = mapping[["abbrev_region", "suggested_label"]].rename(columns={"abbrev_region": "region"})


# --- 5) CHARGER UN FICHIER -----------------------------------------------------
def load_one_score(motor_score):
    path = RESULTS_CSV_TEMPLATE.format(MOTOR_SCORE=motor_score)
    print(f"📂 Lecture : {path}")

    df = pd.read_csv(path)
    df["Motor Outcome"] = motor_score

    # Remplacer l'abréviation par le vrai nom si dispo
    df = df.merge(mapping, on="region", how="left")
    df["Node Region"] = df["suggested_label"].fillna(df["region"])

    # Ajouter Hemisphere IPSI/CONTRA
    df["Hemisphere"] = df["Node Region"].apply(lambda x: hemisphere_label(x, LESION_SIDE))
    df["Node Region"] = df["Node Region"].apply(clean_region_name)

    # Extraire label DK
    df["DK_label"] = df["Node Region"].apply(extract_dk_label)

    # Ajouter réseau Yeo7
    df["Network"] = df["DK_label"].apply(yeo7_network)

    return df


# --- 6) CONCATÉNER & FILTRER ---------------------------------------------------
dfs = [load_one_score(ms) for ms in MOTOR_SCORES]
df_all = pd.concat(dfs, ignore_index=True)

sig = df_all[df_all["fdr_sig"] == True].copy()
print(f"✅ {len(sig)} lignes significatives trouvées.")


# --- 7) ARRONDIR ---------------------------------------------------------------
for col in ["partial_r", "partial_q"]:
    if col in sig.columns:
        sig[col] = sig[col].round(DECIMALS)


# --- 8) EXPORT PAR METRIC ------------------------------------------------------
os.makedirs(OUT_DIR, exist_ok=True)

sig = sig.rename(columns={
    "partial_r": "R Partial Correlation",
    "partial_q": "P Value Corrected"
})

cols_final = [
    "Node Region", "Hemisphere", "Network",
    "Motor Outcome", "R Partial Correlation",
    "P Value Corrected", "metric"
]

sig = sig[cols_final]

for metric, sub in sig.groupby("metric"):
    
    # Ordre de tri hémisphérique
    hemi_order = {"IPSI": 0, "CONTRA": 1, "Unknown": 2}
    sub["HemisphereOrder"] = sub["Hemisphere"].map(hemi_order)

    # Tri final
    sub = sub.sort_values(
        by=["Motor Outcome", "HemisphereOrder", "R Partial Correlation"],
        ascending=[True, True, False]
    ).drop(columns=["HemisphereOrder", "metric"])

    # Nom propre
    safe_name = re.sub(r"[^A-Za-z0-9_-]+", "_", str(metric))
    out_path = os.path.join(OUT_DIR, f"supplementary_{safe_name}_by_motor_score.csv")

    sub.to_csv(out_path, index=False, float_format=f"%.{DECIMALS}f")

    print(f"💾 Export : {out_path}")

print("\n🎉 Terminé !")
