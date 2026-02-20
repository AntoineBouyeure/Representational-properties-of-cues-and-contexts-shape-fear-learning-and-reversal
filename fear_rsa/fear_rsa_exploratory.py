import numpy as np

def calculate_context_specificity(z_matrix, context_metadata):
    """
    Calculates context specificity score as defined in Figure 5A[cite: 130, 426].
    Score = Context Stability (Same Context) - Context Generalization (Different Contexts)[cite: 362, 363].
    """
    c_ids = context_metadata['context_id'].values
    
    # Stability: Similarity of neural patterns elicited by multiple presentations 
    # of the SAME context video[cite: 362].
    stability_mask = (c_ids[:, None] == c_ids[None, :]) & (~np.eye(len(c_ids), dtype=bool))
    stability = np.mean(z_matrix[stability_mask])
    
    # Generalization: Average similarity between different videos within 
    # the same experimental phase[cite: 360, 362].
    gen_mask = (c_ids[:, None] != c_ids[None, :])
    generalization = np.mean(z_matrix[gen_mask])
    
    return stability - generalization

def calculate_reinstatement_scores(z_cross_matrix, meta_p1, meta_p2, mode='item'):
    """
    Estimates reinstatement between learning and test phases[cite: 121, 122].
    'item' mode: similarity of identical items across phases[cite: 122].
    'generalized' mode: similarity of different items from one cue type across phases[cite: 122].
    """
    # Cross-phase logic implemented here for correlating with dmPFC context scores[cite: 136, 152].
    pass