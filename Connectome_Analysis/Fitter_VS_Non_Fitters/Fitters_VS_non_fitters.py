#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Nov  6 13:34:14 2025

@author: thomas.jacquemont
"""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

df_meta = pd.read_csv('/home/thomas.jacquemont/cenir_thomas.jacquemont/PREP_AVC/DeepLearning_Motor_Prediction/PREP_Database/Base_PREP_Thomas.csv')

df_meta = df_meta[['numero', 'FM_J7', 'FM_imput_M3']].dropna()

# Compute residuals relative to the proportional recovery line
df_meta['Initial_Impairment'] = 60 - df_meta["FM_J7"]
df_meta['Motor_Recovery'] = df_meta["FM_imput_M3"]- df_meta['FM_J7']
df_meta["expected_recovery"] = 0.7 * (df_meta['Initial_Impairment'])
df_meta["residual"] = df_meta['Motor_Recovery'] - df_meta["expected_recovery"]

# Clustering on residuals (2 clusters: proportional vs. non-proportional)
X = df_meta[["residual"]].values  # you can also try [["FM_J7", "FM_imput_M3", "residual"]]
kmeans = KMeans(n_clusters=2, random_state=42)
df_meta["cluster"] = kmeans.fit_predict(X)

# Identify which cluster corresponds to "proportional"
cluster_means = df_meta.groupby("cluster")["residual"].mean()
prop_cluster = cluster_means.abs().idxmin()  # cluster with residuals near 0
df_meta["group"] = np.where(df_meta["cluster"] == prop_cluster, "Proportional", "Non-proportional")

proportional_ids = df_meta.loc[df_meta["group"] == "Proportional", "numero"].tolist()
non_proportional_ids = df_meta.loc[df_meta["group"] == "Non-proportional", "numero"].tolist()

print(f"✅ {len(proportional_ids)} proportional patients")
print(f"✅ {len(non_proportional_ids)} non-proportional patients\n")

print("Proportional recovery patient IDs:")
print(proportional_ids)
print("\nNon-proportional recovery patient IDs:")
print(non_proportional_ids)

# Plot
plt.figure(figsize=(7, 6))
sns.scatterplot(
    x="Initial_Impairment", y="Motor_Recovery", hue="group",
    data=df_meta, palette={"Proportional": "royalblue", "Non-proportional": "orange"}, s=70
)

# Add the proportional recovery line
x_line = np.linspace(0, 60, 100)
y_line = 0.7 * (x_line)
plt.plot(x_line, y_line, color="red", linewidth=2, label="y = 0.7(60 - x)")

plt.xlabel("Motor Initial impairment (FM_J7)")
plt.ylabel("Motor Recovery (FM_imput_M3)")
plt.title("Clustering of proportional vs non-proportional recovery")
plt.legend()
plt.grid(True)
plt.show()
