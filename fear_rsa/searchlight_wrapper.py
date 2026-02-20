from brainiak.searchlight.searchlight import Searchlight
from nilearn.image import new_img_like
import numpy as np
from .fear_rsa_core import calculate_similarity_matrix, get_item_stability, get_cue_generalization

def run_fear_searchlight(anat_mask, beta_data, metadata, radius=5):
    """
    [cite_start]Runs whole-brain searchlight RSA with 5mm radius[cite: 368].
    [cite_start]Restricts analysis to grey matter mask[cite: 377].
    """
    sl = Searchlight(sl_rad=radius, max_blk_size=5)
    sl.distribute([beta_data], anat_mask)
    
    def rsa_kernel(data, sl_mask, myrad, sl_params):
        voxels = data[0].reshape(data[0].shape[0], -1)
        if np.isnan(voxels).all(): return None
        
        z_mat = calculate_similarity_matrix(voxels)
        
        # [cite_start]Calculate metrics for each functional cue type [cite: 66, 114]
        res = {}
        for c_type in ['CS++', 'CS--', 'CS+-', 'CS-+']:
            res[f'{c_type}_stability'] = get_item_stability(z_mat, metadata, c_type)
            res[f'{c_type}_generalization'] = get_cue_generalization(z_mat, metadata, c_type)
        return res

    return sl.run_searchlight(rsa_kernel)