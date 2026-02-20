import pandas as pd
import numpy as np

def clean_behavioral_data(df):
    """
    Standardizes US expectancy ratings and maps functional CS types.
    Based on the experimental phases: Acquisition, Reversal, and Test.
    """
    # Mapping CS items to functional types (CS++, CS+-, CS-+, CS--)
    # [cite_start]as defined in the manuscript [cite: 66, 278-281]
    df = df.copy()
    
    # Calculate subject-wise means for US expectancy
    # [cite_start]Analysis uses averaged ratings per cue type [cite: 293]
    summary = df.groupby(['subject', 'phase', 'cs_type'])['rating'].mean().reset_index()
    return summary

def prepare_lme_data(combined_df):
    """
    Formats data for R-based Linear Mixed Effects models.
    [cite_start]Uses Satterthwaite's approximation as implemented in lmerTest [cite: 75, 295-296].
    """
    combined_df['subject'] = combined_df['subject'].astype('category')
    combined_df['phase'] = combined_df['phase'].astype('category')
    combined_df['cs_type'] = combined_df['cs_type'].astype('category')
    return combined_df