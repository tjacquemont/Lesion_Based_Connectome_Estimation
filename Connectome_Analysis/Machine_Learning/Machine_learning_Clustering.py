#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Dec  2 15:33:02 2025

@author: thomas-jacquemont-fulneau
"""
import numpy as np
import os
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier

from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.linear_model import LinearRegression

############## FUNCTION ##############
def load_connectome(connectome_path):
    connectome = np.loadtxt(connectome_path, delimiter=",")
    return connectome

def residualize(X, covariates):
    """
    X : numpy array shape (n_samples, n_features)
    covariates : DataFrame (n_samples, n_covariates)
    
    return : X_residualized
    """
    lr = LinearRegression()
    lr.fit(covariates, X)
    pred = lr.predict(covariates)
    residuals = X - pred
    return residuals

def evaluate_models(X, y, models, n_splits=5, use_PCA=True):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0)

    results = {name: {"acc": [], "balanced_acc": []} for name in models}

    for train_idx, test_idx in skf.split(X, y):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        for name, clf in models.items():
            if use_PCA:
                pipe = Pipeline([
                    ("scaler", StandardScaler()),
                    ("pca", PCA(n_components=0.50)),
                    ("clf", clf)
                    ])
            else:
                pipe = Pipeline([
                    ("scaler", StandardScaler()),
                    ("clf", clf)
                    ])

            pipe.fit(X_train, y_train)
            y_pred = pipe.predict(X_test)

            results[name]["acc"].append(accuracy_score(y_test, y_pred))
            results[name]["balanced_acc"].append(balanced_accuracy_score(y_test, y_pred))

    return results

############### PARAMETRES ##################
clinical_path = '/home/thomas.jacquemont/cenir_thomas.jacquemont/PREP_AVC/DeepLearning_Motor_Prediction/PREP_Database/Base_PREP_Thomas.csv'
connection_matrix_dir = '/home/thomas.jacquemont/cenir_thomas.jacquemont/PREP_AVC/Stroke_Connectomics/Data/Connectomes_matrix/All'
nodes_csv_path ='/home/thomas.jacquemont/cenir_thomas.jacquemont/PREP_AVC/Stroke_Connectomics/Results/Connectome_Topology_Analysis/subjects_nodal_metrics.csv'
metrics = ["degree", "strength", "clustering", "betweenness"]
list_imaging_features = ['connections', 'nodes_metrics']
list_of_covariables = ['Age', 'Volume']
condition_dict = {"FM_J7" : 20,
             "SAFE_J3" : 8
    }
condition  = "SAFE_J3" # ou FM_J7
motor_score = 'FM_M3_J7_Max_Recovery_ratio' 
use_PCA=False
PCA_nb_components=0.9
# motor_score = 'FM_imput_M3'
variables_of_interest = ['numero', condition, motor_score] + list_of_covariables

models = {
    "LogReg" : LogisticRegression(max_iter=1000, class_weight="balanced"),
    "SVM"    : SVC(kernel="poly", class_weight="balanced"),
    "RF"     : RandomForestClassifier(n_estimators=300, class_weight="balanced"),
    "GB"     : GradientBoostingClassifier(),
    "MLP"    : MLPClassifier(hidden_layer_sizes=(64, 32, 16),
                             max_iter=300,
                             alpha=1e-4)
}
###########################################
patient_list = [x.split('_')[1] for x in os.listdir(connection_matrix_dir)]

clinical = pd.read_csv(clinical_path)
filtered_clinical = clinical[clinical['numero'].isin(patient_list)]

# Patients graves en aigu :
severe = filtered_clinical[filtered_clinical[condition] < condition_dict[condition]].copy()
Patients_clin = severe[variables_of_interest].dropna()
print(Patients_clin.shape) 


# Clustering according to motor_score selection par silhouette score
X_clin = Patients_clin[motor_score].values
scores = {}
for k in range(2, 10):
    km = KMeans(n_clusters=k, random_state=0)
    if len(X_clin.shape)==1:
        X_clin = X_clin.reshape(-1,1)
    labels = km.fit_predict(X_clin)
    scores[k] = silhouette_score(X_clin, labels)
print(scores)
best_k = max(scores, key=scores.get)
print("Meilleur k:", best_k)

kmeans = KMeans(n_clusters=best_k, random_state=0)
Patients_clin["cluster_clinical"] = kmeans.fit_predict(X_clin)

# Charging Connetomes
conn_dict = {}

for sid in Patients_clin['numero']:
    connectome_path = os.path.join(
        connection_matrix_dir,
        f'connectome_{sid}_aff_nr_nodif_brain_to_template_B0_THROMBO_Mask_to_mni.csv'
    )
    mat = load_connectome(connectome_path)
    triu_idx = np.triu_indices_from(mat, k=1)
    feat = mat[triu_idx]
    conn_dict[sid] = feat

Patients_clin = Patients_clin.set_index("numero").sort_index()
X_conn = np.vstack([conn_dict[sid] for sid in Patients_clin.index])

# Charging topologic analysis
nodes = pd.read_csv(nodes_csv_path)
nodes_severe = nodes[nodes["subject_id"].isin(Patients_clin.index)].copy()

wide_dfs = []

for m in metrics:
    wide = nodes_severe.pivot_table(
        index="subject_id",
        columns="region",
        values=m
    )
    wide.columns = [f"{m}_{c}" for c in wide.columns]
    wide_dfs.append(wide)

X_nodes = pd.concat(wide_dfs, axis=1).sort_index()

y = Patients_clin["cluster_clinical"].values

# Alignement
X_nodes = X_nodes.loc[Patients_clin.index]

###############################################################################
for features in list_imaging_features:
    if features=='connections':
        X_imaging = X_conn
    elif features=='nodes_metrics':
        X_imaging = X_nodes.values 
    print(f'IMAGING METRICS : {features}')
    covars = Patients_clin[list_of_covariables]
    X_img_res = residualize(X_imaging, covars)
    results = evaluate_models(X_img_res, y, models, n_splits=5)
    for model, scores in results.items():
        print(f"--- {model} ---")
        print(f"Accuracy : {np.mean(scores['acc']):.3f} ± {np.std(scores['acc']):.3f}")
        print(f"Accuracy : {np.mean(scores['balanced_acc']):.3f} ± {np.std(scores['balanced_acc']):.3f}")
    print()