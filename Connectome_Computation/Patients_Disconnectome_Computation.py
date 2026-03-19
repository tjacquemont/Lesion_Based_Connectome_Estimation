#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Oct 21 12:13:32 2025

@author: thomas.jacquemont
"""

# Filtering Normative Tracks
import numpy as np
from dipy.io.streamline import load_tractogram, save_tractogram
from dipy.io.stateful_tractogram import StatefulTractogram, Space
import nibabel as nib

tck_in = "/home/thomas.jacquemont/cenir_thomas.jacquemont/PREP_AVC/Stroke_Connectomics/Connectome/Data/Standarized_Patients/all_normative.tck"
ref = "/home/thomas.jacquemont/cenir_thomas.jacquemont/PREP_AVC/Stroke_Connectomics/Connectome/Data/Standarized_Patients/tdi.nii.gz"  # juste pour la géométrie/espace
N = 200_000
alpha = 0.5  # 0.5 à 1.0 marche bien

# Charger tracto & poids (densités moyennes)
sft = load_tractogram(tck_in, reference=ref, bbox_valid_check=False)
sft.to_space(Space.RASMM)
streamlines = list(sft.streamlines)
dens = np.loadtxt("/home/thomas.jacquemont/cenir_thomas.jacquemont/PREP_AVC/Stroke_Connectomics/Data/Templates/Normative_tracks/tdi_mean_per_streamline.txt")
dens = np.clip(dens, 1e-6, None)

# Poids inverses de densité
w = (1.0 / (dens ** alpha))
p = w / w.sum()

# Tirage sans remise de N fibres, pondéré par p
idx = np.random.default_rng().choice(len(streamlines), size=N, replace=False, p=p)
sub = [streamlines[i] for i in idx]

out = StatefulTractogram(sub, nib.load(ref), Space.RASMM)
save_tractogram(out, "/home/thomas.jacquemont/cenir_thomas.jacquemont/PREP_AVC/Stroke_Connectomics/Data/Templates/Normative_tracks/all_normative_200k.tck", bbox_valid_check=False)


# Patients Tractogramme Filtering
from dipy.tracking.streamline import values_from_volume
from dipy.io.stateful_tractogram import StatefulTractogram, Space
from dipy.io.streamline import load_tractogram, save_tractogram
import random
import nibabel as nib
import numpy as np
import os
import subprocess

def run_command(command):
#    """Executes a shell command and raises an exception if it fails."""
    try:
        subprocess.run(command, shell=True, check=True, text=True)
    except subprocess.CalledProcessError as e:
        print(f"Error executing command: {command}")
        raise

Left_patient_folder = '/network/iss/cenir/analyse/irm/users/thomas.jacquemont/PREP_AVC/Stroke_Connectomics/Data/Disconnectomes/Filtered_Disconnectome_by_side/Left'
Right2Left_patient_folder = '/network/iss/cenir/analyse/irm/users/thomas.jacquemont/PREP_AVC/Autre/Stroke_ConnectomicsData/Disconnectomes/Filtered_Disconnectome_by_side/Right_to_Left'

out_tractogramm_folder = '/network/iss/cenir/analyse/irm/users/thomas.jacquemont/PREP_AVC/Stroke_Connectomics/Data/Tractogramm/Filtered_Disconnectome_by_side'
out_matrix_folder = '/network/iss/cenir/analyse/irm/users/thomas.jacquemont/PREP_AVC/Stroke_Connectomics/Data/Connectomes_matrix'

standard_tractogram_path = "/network/iss/cenir/analyse/irm/users/thomas.jacquemontPREP_AVC/Stroke_Connectomics/Data/Templates/Normative_tracks/all_normative_200k.tck"
nodes_images_path = '/network/iss/cenir/analyse/irm/users/thomas.jacquemont/PREP_AVC/Autre/Stroke_Connectomics/Data/Templates/Connectome_Computation/fs_aparc_aseg_nodes.mif'

disconnectome_folder = Left_patient_folder

for disconnectome in os.listdir(disconnectome_folder):
    disconnectome_path = os.path.join(disconnectome_folder, disconnectome)
    tractogramm_subfolder = os.path.join(out_tractogramm_folder, disconnectome_folder.split('/')[-1])
    out_tractogramm_path = os.path.join(tractogramm_subfolder, disconnectome.replace('disconnectome_', 'tractogramm_').replace('.nii','.tck'))
    
    # === LOAD DATA ===
    disconnectome_img = nib.load(disconnectome_path)
    disconnectome_data = disconnectome_img.get_fdata()
    
    sft = load_tractogram(standard_tractogram_path, reference=disconnectome_path, bbox_valid_check=False)
    sft.to_space(Space.VOX)
    streamlines = list(sft.streamlines)
    print(f"Loaded {len(streamlines)} streamlines")
    
    # === COMPUTE PER-STREAMLINE DISCONNECTION PROBABILITY ===
    prob_disc = np.zeros(len(streamlines))
    
    for i, sl in enumerate(streamlines):
        if i % 1000 == 0:
            print(f"Processing streamline {i}/{len(streamlines)} ({100*i/len(streamlines):.1f}%)")
        vals = values_from_volume(disconnectome_data, [sl], affine=np.eye(4))[0]
        vals = np.clip(vals, 0, 1)
        p_not_disc = np.mean(1 - vals)
        prob_disc[i] = 1 - p_not_disc
    
    print(f"Computed disconnection probabilities. Mean={prob_disc.mean():.3f}")
    
    # === STOCHASTIC SAMPLING ===
    # For each streamline: keep it with probability (1 - P_disc)
    rng = np.random.default_rng()
    keep_mask = rng.random(len(prob_disc)) > prob_disc
    n_keep = np.sum(keep_mask)
    print(f"Keeping {n_keep} streamlines ({100*n_keep/len(prob_disc):.2f}%)")
    
    # === BUILD NEW STOCHASTIC TRACTOGRAM ===
    streamlines_kept = [s for s, keep in zip(streamlines, keep_mask) if keep]
    sft_stochastic = StatefulTractogram(streamlines_kept, disconnectome_img, Space.VOX)
    
    save_tractogram(sft_stochastic, out_tractogramm_path, bbox_valid_check=False)

    # === DISCONNECTION MATRIX COMPUTING ===
    matrix_subfolder = os.path.join(out_matrix_folder, disconnectome_folder.split('/')[-1])
    out_matrix_path = os.path.join(tractogramm_subfolder, disconnectome.replace('connectome_', 'tractogramm_').replace('.nii','.csv'))
    cmd_tck2connectome = 'tck2connectome  {out_tractogramm_path} {nodes_images_path} {out_matrix_path} -assignment_radial_search 2 -symmetric -zero_diagonal'
    run_command(cmd_tck2connectome)