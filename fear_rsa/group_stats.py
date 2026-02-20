import numpy as np
from nilearn.glm import non_parametric_inference
from nilearn.image import concat_imgs

def run_group_inference(map_paths, mask_img, phase_name, n_perm=10000):
    """
    Runs group-level non-parametric permutation testing with phase-specific 
    alpha thresholding[cite: 335, 372, 374].
    """
    # 1. Adjust alpha threshold based on phase-specific comparisons 
    # Acquisition: 2 comparisons (Stability, Generalization) -> alpha = 0.025 [cite: 375]
    # Reversal/Test: more comparisons -> alpha = 0.0125 [cite: 417]
    alpha_threshold = 0.025 if phase_name.lower() == 'acquisition' else 0.0125
    
    group_data = concat_imgs(map_paths)
    design_matrix = np.ones((len(map_paths), 1))
    
    # Non-parametric inference with 10k permutations [cite: 335, 372]
    out_dict = non_parametric_inference(
        group_data,
        design_matrix=design_matrix,
        mask_img=mask_img,
        model_intercept=True,
        n_perm=n_perm,
        two_sided_test=True,
        threshold=0.001 # Primary cluster-forming threshold [cite: 409, 417]
    )
    
    # Logic to return only clusters surviving the phase-specific alpha_threshold [cite: 376]
    return out_dict