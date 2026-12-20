# Leakage-free comparison of hybrid resampling techniques with ensemble classifiers for imbalanced stroke prediction

Code for the study comparing SMOTE-ENN and SMOTETomek with conventional SMOTE, training on the original
data, and cost-sensitive class weighting, each combined with Random Forest, AdaBoost, and XGBoost.

## Contents
| File | Description |
|---|---|
| `stroke_pipeline.ipynb` | Complete analysis, ready for Google Colab |
| `stroke_pipeline.py` | The same analysis as a Python script |
| `requirements.txt` | Package versions used for the reported results (Python 3.13) |

## Data
The dataset is not included. Download `healthcare-dataset-stroke-data.csv` from
[Kaggle](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset) and either place it in the
working directory or set the environment variable `STROKE_CSV` to its path.

## Running
**Google Colab:** open the notebook, run the install cell, upload the CSV when prompted, then *Run all*.
Mounting Google Drive (enabled by default) keeps checkpoints, so an interrupted run can be resumed with *Run all*.

**Local:**
```bash
pip install -r requirements.txt          # Figure 1 also needs the Graphviz system binary
export STROKE_CSV=healthcare-dataset-stroke-data.csv
python stroke_pipeline.py                # outputs in ./results (set OUT_DIR to change)
```
A full run takes several hours on a CPU. `FAST_MODE=1` runs a reduced version for functional testing only;
its numbers are not valid results.

## Method summary
- Stratified 80:20 train-test split (seed 42); the test set is used once.
- Median imputation, encoding, scaling, and resampling are fitted inside an `imblearn` pipeline on training folds only.
- Hyperparameters: stratified 5-fold grid search (ROC-AUC).
- Decision threshold: maximum F1 subject to recall >= 0.75 on out-of-fold training predictions, then frozen.
- Model selection: cross-validated ROC-AUC.
- Evaluation: recall, specificity, precision, F1, ROC-AUC, PR-AUC, Brier score, calibration; stratified bootstrap
  and Wilson CIs; DeLong, paired bootstrap, and exact McNemar tests with Holm adjustment; repeated stratified
  5x5 cross-validation with the corrected resampled t-test and Friedman-Nemenyi ranks.
- Robustness analysis: SMOTE-NC variants. Sensitivity analyses: class weights added to resampling; wider grids.

## Outputs (`results/`)
| Manuscript | File |
|---|---|
| Table 3 | `tables/table3_search_space.csv` |
| Table 4 | `tables/table4_selected_hyperparameters.csv` |
| Table 5 | `tables/table5_baseline.csv` |
| Table 6 | `tables/table6_tuned_models.csv` |
| Table 7 | `tables/table7_threshold_independent.csv` |
| Table 8 | `tables/table8_selected_and_alternatives.csv` |
| SMOTE vs SMOTE-NC robustness analysis | `tables/table_robustness_smote_vs_smotenc.csv`, `figures/figure_robustness_smote_vs_smotenc` |
| Figures 1–7 | `figures/figure1_research_flow` … `figures/figure7_roc_pr_curves` |
| Statistical tests | `tables/paired_tests_*.csv`, `tables/repeated_cv_tests_*.csv`; Friedman–Nemenyi in `run_log.json` |
| Sensitivity analyses | `tables/sensitivity_*.csv` |
| Full results | `tables/tuned_models_full.csv`, `tables/repeated_cv_per_fold.csv`, `tables/repeated_cv_summary.csv` |
| Run log (versions, seeds, split, search spaces, selected hyperparameters) | `run_log.json` |

All outputs are also collected in `results/results_bundle.zip`.

## Citation
[Add the article reference after publication.]
