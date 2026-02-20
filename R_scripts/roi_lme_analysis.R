# Load necessary libraries
library(lme4)
library(lmerTest)
library(emmeans)
library(ggplot2)
library(dplyr)

# -------------------------------------------------------------------------
# 1. Behavioral Analysis: US Expectancy Ratings
# -------------------------------------------------------------------------
# Analyzes the effect of CS type and experimental phase on expectancy[cite: 75].
run_behavioral_lme <- function(df) {
  # LME with Satterthwaite's approximation [cite: 295-296]
  model <- lmer(rating ~ cs_type * phase + (1 | subject), data = df)
  print(anova(model))
  
  # Post-hoc pairwise comparisons (Bonferroni corrected) [cite: 76]
  posthoc <- emmeans(model, pairwise ~ cs_type | phase, adjust = "bonferroni")
  return(posthoc)
}

# -------------------------------------------------------------------------
# 2. Reinstatement Analysis
# -------------------------------------------------------------------------
# Compares item vs. generalized reinstatement across phases [cite: 121-127].
# "item" mode = similarity of identical items across phases.
# "generalized" mode = similarity of different items from one cue type.
analyze_reinstatement <- function(df_roi, roi_name) {
  # LME for experimental phase and CS type [cite: 121]
  model <- lmer(reinstatement_value ~ phase * cs_type + (1 | subject), data = df_roi)
  cat("\nReinstatement Results for ROI:", roi_name, "\n")
  print(anova(model))
  
  # Reversal-Testold item reinstatement vs Acquisition-Testold [cite: 125]
  # Specifically used for IFG and dmPFC [cite: 124, 126]
  return(model)
}

# -------------------------------------------------------------------------
# 3. Context Specificity Predictors
# -------------------------------------------------------------------------
# Tests if increased context specificity during reversal predicts reinstatement [cite: 135-146].
# Specifically used for ACC/SFG, Precuneus, and dmPFC [cite: 142-145].
run_context_prediction <- function(df_combined) {
  # Predict reinstatement by the interaction of context specificity and cue type [cite: 139]
  # For cues that changed contingencies (CS-+ and CS+-) [cite: 138]
  model <- lmer(reinstatement ~ context_specificity_diff * cs_type + (1 | subject), 
                data = df_combined)
  
  # Correction for multiple comparisons (FDR) [cite: 140]
  summary_stats <- summary(model)
  return(summary_stats)
}

# -------------------------------------------------------------------------
# MAIN EXECUTION BLOCK
# -------------------------------------------------------------------------
# Load subject-wise measures extracted from Python (roi_extraction.py)
# df_roi <- read.csv("extracted_roi_values.csv")

# 1. Behavioral check
# run_behavioral_lme(behavior_df)

# 2. Reinstatement in IFG (Item) and dmPFC (Generalized) [cite: 124-126]
# analyze_reinstatement(df_roi_ifg, "IFG")

# 3. Context specificity vs. Reinstatement in ACC/SFG [cite: 142]
# run_context_prediction(df_acc_sfg)