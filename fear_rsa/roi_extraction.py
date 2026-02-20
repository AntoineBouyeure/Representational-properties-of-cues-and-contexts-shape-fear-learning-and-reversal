import pandas as pd
import numpy as np
from nilearn.maskers import NiftiLabelsMasker
from nilearn.regions import connected_regions
from nilearn.image import math_img

def extract_roi_values(group_stat_map, subject_maps, p_threshold=0.05, min_size=1500):
    """
    Extracts subject-wise values from significant group-level clusters.
    
    Args:
        group_stat_map: The FWE-corrected group results map[cite: 334].
        subject_maps: List of subject-level searchlight RSA maps.
        p_threshold: The Bonferroni-adjusted alpha (e.g., 0.025 or 0.0125)[cite: 374, 375].
        min_size: Minimum ROI size in mm3 (default 1500 as per manuscript)[cite: 381].
    """
    # 1. Define individual ROIs from significant clusters [cite: 381]
    # Uses nilearn's connected_regions to isolate clusters like ACC, dmPFC, and MTG [cite: 422]
    regions_img, _ = connected_regions(group_stat_map, min_region_size=min_size)
    
    # 2. Extract values for each subject
    # This prepares the data for the LME models with 'participant' as a random effect [cite: 75, 295]
    masker = NiftiLabelsMasker(labels_img=regions_img, resampling_target="data")
    roi_data = []
    
    for sub_idx, sub_map in enumerate(subject_maps):
        values = masker.fit_transform(sub_map)
        roi_data.append(values.flatten())
        
    return pd.DataFrame(roi_data), regions_img

def save_for_r_analysis(df, subject_ids, output_path):
    """
    Saves the extracted ROI values to a CSV format compatible with R's lme4 package[cite: 296, 383].
    """
    df['subject'] = subject_ids
    df.to_csv(output_path, index=False)