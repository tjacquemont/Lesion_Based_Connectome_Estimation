#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Sep 16 09:23:23 2025

@author: thomas.jacquemont
"""

import os
import pandas as pd
import subprocess
import shutil

def run_command(command):
#    """Executes a shell command and raises an exception if it fails."""
    try:
        subprocess.run(command, shell=True, check=True, text=True)
    except subprocess.CalledProcessError as e:
        print(f"Error executing command: {command}")
        raise

###############################################################################
FA_template_to_MNI_matrix_path = '/home/thomas.jacquemont/Test/PREP_AVC/FA_template_to_MNI/AnTS_Rigid_Affine/FA_template_to_mni0GenericAffine.mat'
MNI_FA_template_path = '/home/thomas.jacquemont/cenir_thomas.jacquemont/PREP_AVC/Autre/Annibale_Disconection_project/Test/FMRIB58_FA_1mm.nii.gz'
database_path = '/home/thomas.jacquemont/cenir_thomas.jacquemont/PREP_AVC/PREP_Database/Base_PREP_Thomas.csv'
Normalized_mask_folder = '/home/thomas.jacquemont/cenir_thomas.jacquemont/PREP_AVC/Autre/Annibale_Disconection_project/Data/Mask_to_MNI'

data = pd.read_csv(database_path, sep=';')

Norm_lesions_mask_path = data[['numero', 'Lesion_Mask_Norm']].dropna()
patient_issue = []

for index, row in Norm_lesions_mask_path.iterrows(): 
    try:
        subject_id = row['numero']
        input_image_path = row['Lesion_Mask_Norm']
        patient_image_directory = os.path.dirname(input_image_path)
        output_image_path = os.path.join(patient_image_directory, 
                                         'aff_nr_nodif_brain_to_template_B0_THROMBO_Mask_to_mni.nii')
        
        # Commande ANTs
        cmd = f"antsApplyTransforms -d 3 -i {input_image_path} -r {MNI_FA_template_path} -o {output_image_path} -t {FA_template_to_MNI_matrix_path}  --interpolation NearestNeighbor"
        
        # Exécution de la commande
        run_command(cmd)
        
        # Mise à jour du dataframe
        data.loc[data['numero'] == subject_id, 'Lesion_Mask_Norm_to_MNI'] = output_image_path
        
        # Copie dans le dossier normalisé
        shutil.copy(output_image_path, 
                    os.path.join(Normalized_mask_folder, f'{subject_id}_aff_nr_nodif_brain_to_template_B0_THROMBO_Mask_to_mni.nii'))
        
        print(f"[INFO] Subject {subject_id} processed successfully.")
        
    except Exception as e:
        print(f"[ERROR] Failed to process subject {row['numero']}: {e}")
        patient_issue += [row['numero']]
        
