import numpy as np

def calculate_similarity_matrix(beta_series):
    """
    Computes a Fisher-z transformed correlation matrix for a beta series[cite: 352].
    Input: (trials x voxels) array.
    """
    corr_matrix = np.corrcoef(beta_series)
    # Clip to avoid infinity in arctanh and apply Fisher r-to-z [cite: 352]
    z_matrix = np.arctanh(np.clip(corr_matrix, -0.999, 0.999))
    return z_matrix

def get_item_stability(z_matrix, metadata, target_type):
    """
    Average similarity between different presentations of the SAME item[cite: 355, 356].
    """
    indices = metadata[metadata['cs_type'] == target_type].index
    sub_matrix = z_matrix[np.ix_(indices, indices)]
    items = metadata.loc[indices, 'item_id'].values
    mask = (items[:, None] == items[None, :]) & (~np.eye(len(items), dtype=bool))
    return np.mean(sub_matrix[mask]) if np.any(mask) else np.nan

def get_cue_generalization(z_matrix, metadata, target_type):
    """
    Average similarity between different items of the SAME valence category[cite: 358, 359].
    """
    indices = metadata[metadata['cs_type'] == target_type].index
    sub_matrix = z_matrix[np.ix_(indices, indices)]
    items = metadata.loc[indices, 'item_id'].values
    mask = (items[:, None] != items[None, :])
    return np.mean(sub_matrix[mask]) if np.any(mask) else np.nan

def get_representational_specificity(z_matrix, metadata, target_type):
    """
    Quantifies the amount of item-specific information in a representation[cite: 50].
    Difference between item stability and cue generalization[cite: 50].
    """
    stability = get_item_stability(z_matrix, metadata, target_type)
    generalization = get_cue_generalization(z_matrix, metadata, target_type)
    return stability - generalization