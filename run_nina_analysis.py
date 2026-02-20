import os
import pandas as pd
from nilearn.image import load_img, save_img
from fear_rsa import behavioral_utils as bhv
from fear_rsa import searchlight_wrapper as sl
from fear_rsa import group_stats as gs
from fear_rsa import roi_extraction as rex

# -------------------------------------------------------------------------
# 1. SETUP & PATHS
# -------------------------------------------------------------------------
# Aligned with multi-day paradigm: Acquisition, Reversal, and Test phases [cite: 64]
data_root = './data/derivatives/fmriprep/'
output_dir = './results/'
subjects = [f'sub-{i:02d}' for i in range(1, 25)] # Final sample N=24 [cite: 243]
phases = ['acquisition', 'reversal', 'testnew', 'testold']
gm_mask_path = './metadata/group_grey_matter_mask.nii.gz'

def main():
    # Create output directories
    os.makedirs(os.path.join(output_dir, 'subject_maps'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'group_results'), exist_ok=True)

    # -------------------------------------------------------------------------
    # 2. SUBJECT-LEVEL RSA (SEARCHLIGHT)
    # -------------------------------------------------------------------------
    # Processes Item Stability and Cue Generalization [cite: 354-360]
    for sub in subjects:
        print(f"--- Processing {sub} ---")
        
        # Prepare behavioral labels (US expectancy and CS type mapping) [cite: 66, 293]
        bhv_file = f'./data/raw/{sub}_events.tsv'
        clean_events = bhv.clean_behavioral_data(pd.read_csv(bhv_file, sep='\t'))
        
        for phase in phases:
            # Load LSS Beta series (one volume per trial) [cite: 339-341]
            beta_path = f'{data_root}/{sub}/func/{sub}_phase-{phase}_LSS_betas.nii.gz'
            mask_path = f'{data_root}/{sub}/anat/{sub}_gm_mask.nii.gz'
            
            if not os.path.exists(beta_path): continue
            
            # Filter for unreinforced trials only to avoid US confounds [cite: 347-348]
            phase_meta = clean_events[clean_events['phase'] == phase]
            
            # Execute 5mm radius searchlight [cite: 368]
            sl_results = sl.run_fear_searchlight(
                anat_mask=load_img(mask_path).get_fdata(),
                beta_data=load_img(beta_path).get_fdata(),
                metadata=phase_meta,
                radius=5
            )
            
            # Save individual Fisher-z maps for group analysis [cite: 352]
            sl.save_results(sl_results, f"{output_dir}/subject_maps/{sub}_{phase}_rsa.nii.gz")

    # -------------------------------------------------------------------------
    # 3. GROUP-LEVEL INFERENCE
    # -------------------------------------------------------------------------
    # Performs 10,000 permutations with phase-specific alpha thresholds [cite: 335, 372-375]
    for phase in phases:
        print(f"--- Running Group Stats: {phase} ---")
        sub_maps = [f"{output_dir}/subject_maps/{s}_{phase}_rsa.nii.gz" for s in subjects]
        
        # Acquisition uses alpha 0.025; Reversal/Test use 0.0125 [cite: 375, 417]
        group_results = gs.run_group_inference(
            map_paths=sub_maps,
            mask_img=load_img(gm_mask_path),
            phase_name=phase,
            n_perm=10000
        )
        save_img(group_results['thresholded_map'], f"{output_dir}/group_results/{phase}_FWE_corrected.nii.gz")

    # -------------------------------------------------------------------------
    # 4. ROI EXTRACTION FOR R STATS
    # -------------------------------------------------------------------------
    # Extracts clusters (e.g., ACC, dmPFC) for LME modeling in R [cite: 136-137, 379-381]
    print("--- Extracting ROI values for R ---")
    group_map = load_img(f"{output_dir}/group_results/reversal_FWE_corrected.nii.gz")
    
    # Extract values from significant clusters (min size 1500mm3) [cite: 381]
    roi_df, regions_mask = rex.extract_roi_values(
        group_stat_map=group_map,
        subject_maps=[f"{output_dir}/subject_maps/{s}_reversal_rsa.nii.gz" for s in subjects],
        min_size=1500
    )
    
    # Save CSV for R_scripts/master_stats.R 
    roi_df.to_csv(f"{output_dir}/roi_data_for_LME.csv", index=False)
    print("Pipeline Complete. Data ready for R analysis.")

if __name__ == "__main__":
    main()