# Distinct representational properties of cues and contexts shape fear and reversal learning

This repository contains the analysis pipeline for a multi-day fMRI study investigating how the brain represents cues and contexts during fear acquisition, reversal, and extinction.

## Study Overview
Using a narrative-driven paradigm ("Nina the Unlucky Backpacker"), we tracked neural representations across four phases to understand how the brain balances generalized threat detection with item-specific updating.

### Experimental Design
* **Trace Conditioning**: A temporal gap was employed between the conditioned stimulus (CS) and the unconditioned stimulus (US) to engage hippocampus-dependent memory.
* **Contextual Modulation**: CS items were embedded in different sets of natural scene videos (Sets A, B, and C) to test the context-dependency of fear memories.
* **Functional Cue Types**: Cues were categorized based on reinforcement history into CS++ (stable threat), CS+- (extinguished threat), CS-+ (newly acquired threat), and CS-- (stable safety).

## Repository Structure
The code is organized into a modular Python package for neural processing and R scripts for statistical modeling:

```text
fear-reversal-rsa/
├── fear_rsa/               # Core Python package
│   ├── behavioral_utils.py # US expectancy cleaning & cue mapping
│   ├── fear_rsa_core.py    # RSA metrics (Stability, Generalization, Specificity)
│   ├── fear_rsa_exploratory.py # Context specificity & reinstatement logic
│   ├── searchlight_wrapper.py  # BrainIAK searchlight implementation
│   ├── group_stats.py      # 10k permutation testing with phase-specific alpha
│   └── roi_extraction.py   # Subject-wise value extraction for R
├── R_scripts/              # Statistical modeling in R
│   ├── roi_lme_analysis.R  # Modular LME and post-hoc functions
│   └── master_stats.R      # Execution script for R-based hypotheses
├── run_nina_analysis.py    # Master Python entry point for the pipeline
├── requirements.txt        # Package dependencies
└── README.md               # This file
```

## Key Methodology

* Representational Similarity Analysis (RSA): We estimated trial-by-trial BOLD responses using a Least Square Separate (LSS) approach to characterize the "representational geometry" of cues.
* Group Statistics: Significance was assessed via non-parametric permutation testing (10,000 permutations) with cluster-level FWE correction.
* Alpha Thresholding: We used Bonferroni-adjusted thresholds based on the number of comparisons per phase (e.g., 0.025 for acquisition, 0.0125 for reversal).
* Linear Mixed Effects (LME): Behavioral and ROI-level data were analyzed in R using Satterthwaite’s approximation for degrees of freedom.

## Data Availability

* Statistical Maps: Group-level maps for fMRI contrasts and RSA are deposited in NeuroVault: https://identifiers.org/neurovault.collection:23032
* Source Data: Individual-level ratings and RSA searchlight maps are available on OSF: https://doi.org/10.17605/OSF.IO/NGWKA
* Additional data (csv files containing participant demographic information, analysis results, etc. have been uploaded on OSF and/or in the "data" subfolder of this repository.

## Citation
If you use this code or paradigm, please cite:

Bouyeure, A., Pacheco-Estefan, D., Jacob, G., Kobelt, M., Fellner, M. C., Rose, J., & Axmacher, N. (2026). Distinct representational properties of cues and contexts shape fear and reversal learning. eLife.

