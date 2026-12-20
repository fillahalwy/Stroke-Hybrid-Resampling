# -*- coding: utf-8 -*-
# %% [markdown]
# # Leakage-free comparison of hybrid resampling techniques with ensemble classifiers for imbalanced stroke prediction
#
# This notebook reproduces every table and figure of the manuscript.
#
# **Design**
# * All learned preprocessing (median imputation, scaling, one-hot encoding) and resampling are fitted
#   inside an `imblearn` pipeline, so they only ever see training folds.
# * Hyperparameters are tuned by stratified 5-fold grid search (ROC-AUC).
# * The decision threshold is chosen on out-of-fold training predictions (maximum F1 subject to
#   recall >= 0.75) and frozen before the test set is used.
# * Models are selected by cross-validated ROC-AUC; the test set is used once.
# * Uncertainty and comparisons: stratified bootstrap CIs, Wilson CIs, DeLong, paired bootstrap,
#   exact McNemar, Holm adjustment, repeated stratified 5x5 CV with the corrected resampled t-test
#   and Friedman-Nemenyi ranks, Brier score and calibration curves.
#
# **Main analysis:** 5 imbalance-handling conditions (no resampling, class weights, SMOTE, SMOTE-ENN,
# SMOTETomek) x 3 algorithms (Random Forest, AdaBoost, XGBoost) = 15 configurations.
# **Robustness analysis:** SMOTE-NC variants (SMOTENC, SMOTENC-ENN, SMOTENC-Tomek).
# **Sensitivity analyses:** class weights added to resampling; wider hyperparameter grids.
#
# Set `FAST_MODE=1` (environment variable) for a quick smoke test; its numbers are not valid results.

# %%
# =============================================================================
# 1. Imports and configuration
# =============================================================================
import os
import re
import sys
import json
import time
import shutil
import platform
import warnings
from collections import Counter

import joblib
import numpy as np
import pandas as pd
import scipy
from scipy import stats

import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns

import sklearn
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder, FunctionTransformer
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.impute import SimpleImputer
from sklearn.model_selection import (train_test_split, StratifiedKFold, RepeatedStratifiedKFold,
                                     GridSearchCV, cross_val_predict)
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (f1_score, roc_auc_score, average_precision_score, brier_score_loss,
                             confusion_matrix, roc_curve, precision_recall_curve)
from sklearn.calibration import calibration_curve

import imblearn
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE, SMOTENC
from imblearn.combine import SMOTEENN, SMOTETomek
from imblearn.under_sampling import EditedNearestNeighbours, TomekLinks
from imblearn import FunctionSampler

import xgboost
from xgboost import XGBClassifier

warnings.filterwarnings('ignore')
try:
    display  # defined in Jupyter / Colab
except NameError:
    def display(x):
        print(x.to_string() if hasattr(x, 'to_string') else x)

# ---- data and output locations -------------------------------------------------
# Download healthcare-dataset-stroke-data.csv from
# https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset
# and point STROKE_CSV to it (a local path or a URL).
DATA_PATH = os.environ.get('STROKE_CSV', 'healthcare-dataset-stroke-data.csv')
OUT_DIR = os.environ.get('OUT_DIR', 'results')
FAST_MODE = os.environ.get('FAST_MODE', '0') == '1'

# ---- experimental settings ---------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS_TUNING = 5                    # grid search
CV_FOLDS_THRESHOLD = 5                 # out-of-fold predictions for threshold selection (seed 43)
RECALL_MIN = 0.75                      # recall constraint for threshold selection
THRESH_GRID = np.round(np.arange(0.005, 1.0, 0.005), 3)   # 0.005, 0.010, ..., 0.995
N_BOOT = 2000                          # bootstrap replicates
RCV_SPLITS, RCV_REPEATS = 5, 5         # repeated stratified cross-validation (25 outer folds)
INNER_THRESH_FOLDS_RCV = 3             # inner folds for the threshold in each outer fold

RUN_SENSITIVITY = True                 # class weights + resampling; extended grids
MAKE_FIGURE1 = True                    # research-flow diagram (requires graphviz)
RESUME = True                          # reuse finished configurations after an interruption

# ---- configurations ------------------------------------------------------------
# 'None'     : no resampling, no class weights
# 'None+CW'  : no resampling, class weights tuned (cost-sensitive)
# 'SMOTE', 'SMOTE-ENN', 'SMOTETomek'         : resampling after one-hot encoding and scaling
# 'SMOTENC', 'SMOTENC-ENN', 'SMOTENC-Tomek'  : resampling on the original predictors (robustness)
ALGORITHMS = ['Random Forest', 'AdaBoost', 'XGBoost']
RESAMPLED = ['SMOTE', 'SMOTE-ENN', 'SMOTETomek']
MAIN_CONDITIONS = ['None', 'None+CW'] + RESAMPLED
NC_CONDITIONS = ['SMOTENC', 'SMOTENC-ENN', 'SMOTENC-Tomek']
NC_PAIRS = [('SMOTE', 'SMOTENC'), ('SMOTE-ENN', 'SMOTENC-ENN'), ('SMOTETomek', 'SMOTENC-Tomek')]
ALL_CONDITIONS = MAIN_CONDITIONS + NC_CONDITIONS
LABEL = {'None': 'No resampling', 'None+CW': 'No resampling + class weights'}
TABLE_LABEL = {'None': 'No resampling', 'None+CW': 'Class weights'}

# Within-algorithm comparisons of the main analysis (7 per algorithm)
WITHIN_PAIRS = [('SMOTE-ENN', 'SMOTETomek'), ('SMOTE-ENN', 'SMOTE'), ('SMOTETomek', 'SMOTE'),
                ('SMOTE-ENN', 'None'), ('SMOTETomek', 'None'), ('SMOTE', 'None'), ('SMOTE-ENN', 'None+CW')]

if FAST_MODE:
    N_BOOT, RCV_SPLITS, RCV_REPEATS = 200, 3, 1
    CV_FOLDS_TUNING, CV_FOLDS_THRESHOLD = 3, 3

N_JOBS = -1
FIG_DIR = os.path.join(OUT_DIR, 'figures')
TAB_DIR = os.path.join(OUT_DIR, 'tables')
CKPT_DIR = os.path.join(OUT_DIR, 'checkpoints')
for d in (OUT_DIR, FIG_DIR, TAB_DIR, CKPT_DIR):
    os.makedirs(d, exist_ok=True)
np.random.seed(RANDOM_STATE)

# ---- plotting style --------------------------------------------------------------
OKABE_ITO = ['#0072B2', '#D55E00', '#009E73', '#CC79A7', '#E69F00', '#56B4E9', '#F0E442', '#000000']
sns.set_theme(style='whitegrid')
plt.rcParams.update({
    'font.size': 12, 'axes.titlesize': 13, 'axes.labelsize': 12, 'xtick.labelsize': 11,
    'ytick.labelsize': 11, 'legend.fontsize': 10, 'figure.dpi': 110, 'savefig.dpi': 600,
    'savefig.bbox': 'tight', 'axes.titleweight': 'bold'})


def save_fig(fig, name):
    """Save a figure as 600-dpi PNG and as vector PDF."""
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(FIG_DIR, f'{name}.{ext}'))
    plt.close(fig)


def config_key(condition, algo):
    return f'{condition} + {algo}'


def pretty(key):
    condition, algo = key.split(' + ')
    return f'{LABEL.get(condition, condition)} + {algo}'


def is_main(key):
    return key.split(' + ')[0] in MAIN_CONDITIONS


# %%
# =============================================================================
# 2. Run log
# =============================================================================
RUN_LOG = {
    'timestamp_local': time.strftime('%Y-%m-%d %H:%M:%S'),
    'python': sys.version.replace('\n', ' '),
    'platform': platform.platform(),
    'versions': {
        'numpy': np.__version__, 'pandas': pd.__version__, 'scipy': scipy.__version__,
        'scikit-learn': sklearn.__version__, 'imbalanced-learn': imblearn.__version__,
        'xgboost': xgboost.__version__, 'matplotlib': matplotlib.__version__, 'seaborn': sns.__version__},
    'random_state': RANDOM_STATE, 'test_size': TEST_SIZE, 'data_source': DATA_PATH,
    'fast_mode': FAST_MODE, 'cv_folds_tuning': CV_FOLDS_TUNING, 'cv_folds_threshold': CV_FOLDS_THRESHOLD,
    'recall_min': RECALL_MIN, 'threshold_grid': '0.005-0.995, step 0.005',
    'n_boot': N_BOOT, 'repeated_cv': {'n_splits': RCV_SPLITS, 'n_repeats': RCV_REPEATS,
                                      'inner_threshold_folds': INNER_THRESH_FOLDS_RCV},
}
print(json.dumps(RUN_LOG['versions'], indent=2))
if FAST_MODE:
    print('\n*** FAST_MODE: smoke-test settings. These numbers are not valid results. ***\n')


# %%
# =============================================================================
# 3. Data loading and train-test split
#    Before the split, only label-free row operations are applied:
#    the `id` column and the single record with gender = 'Other' are removed.
# =============================================================================
if not (DATA_PATH.startswith('http') or os.path.exists(DATA_PATH)):
    raise FileNotFoundError(
        f'{DATA_PATH} not found. Download healthcare-dataset-stroke-data.csv from '
        'https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset '
        'and set STROKE_CSV to its path.')
df_raw = pd.read_csv(DATA_PATH)
RUN_LOG['raw_shape'] = list(df_raw.shape)
RUN_LOG['raw_class_counts'] = {int(k): int(v) for k, v in df_raw['stroke'].value_counts().items()}

df = df_raw.drop(columns=['id'])
n_before = len(df)
df = df[df['gender'] != 'Other'].reset_index(drop=True)
RUN_LOG['rows_removed_gender_other'] = int(n_before - len(df))
RUN_LOG['rows_after_cleaning'] = int(len(df))
RUN_LOG['bmi_missing_count'] = int(df['bmi'].isna().sum())

TARGET = 'stroke'
CONT_BASE = ['age', 'avg_glucose_level', 'bmi']
BIN_BASE = ['hypertension', 'heart_disease']
CAT_BASE = ['gender', 'ever_married', 'work_type', 'Residence_type', 'smoking_status']
BASE_FEATURES = CONT_BASE + BIN_BASE + CAT_BASE

# Category vocabulary from the data dictionary (not a statistic fitted to the training data)
CATEGORIES = {c: sorted(df[c].astype(str).unique().tolist()) for c in CAT_BASE}
RUN_LOG['categories'] = CATEGORIES

X_all = df[BASE_FEATURES].copy()
y_all = df[TARGET].astype(int).reset_index(drop=True)

X_train, X_test, y_train, y_test = train_test_split(
    X_all, y_all, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y_all)
X_train, X_test = X_train.reset_index(drop=True), X_test.reset_index(drop=True)
y_train, y_test = y_train.reset_index(drop=True), y_test.reset_index(drop=True)

RUN_LOG['split'] = {
    'n_train': int(len(y_train)), 'n_test': int(len(y_test)),
    'train_counts': {int(k): int(v) for k, v in Counter(y_train).items()},
    'test_counts': {int(k): int(v) for k, v in Counter(y_test).items()}}
print('Split:', RUN_LOG['split'])


# %%
# =============================================================================
# 4. Feature construction (Table 2)
#    Fixed row-wise formulas; nothing is learned from the data.
# =============================================================================
ENG_FEATURES = ['age_hypertension', 'age_heart_disease', 'glucose_age_ratio',
                'is_elderly', 'is_diabetic', 'risk_factor_score']


def add_engineered_features(X):
    X = pd.DataFrame(X).copy()
    X['age_hypertension'] = X['age'] * X['hypertension']
    X['age_heart_disease'] = X['age'] * X['heart_disease']
    X['glucose_age_ratio'] = X['avg_glucose_level'] / (X['age'] + 1)
    X['is_elderly'] = (X['age'] >= 60).astype(int)
    X['is_diabetic'] = (X['avg_glucose_level'] >= 200).astype(int)
    X['risk_factor_score'] = (X['hypertension'] + X['heart_disease']
                              + X['is_diabetic'] + X['is_elderly'])
    return X


NUM_AFTER_FE = CONT_BASE + BIN_BASE + ENG_FEATURES


# %%
# =============================================================================
# 5. Pipelines, samplers, models and search spaces
# =============================================================================
def bmi_imputer():
    """Median imputation of BMI, fitted on the training data of each fit."""
    return ColumnTransformer(
        [('bmi', SimpleImputer(strategy='median'), ['bmi'])],
        remainder='passthrough', verbose_feature_names_out=False).set_output(transform='pandas')


def encoder_onehot_scaled():
    """Numeric features standardized; categorical features one-hot encoded (first level dropped)
    and standardized as well."""
    return ColumnTransformer([
        ('num', StandardScaler(), NUM_AFTER_FE),
        ('cat', SkPipeline([('ohe', OneHotEncoder(categories=[CATEGORIES[c] for c in CAT_BASE],
                                                   drop='first', sparse_output=False,
                                                   handle_unknown='ignore')),
                             ('sc', StandardScaler())]), CAT_BASE)],
        verbose_feature_names_out=False)


def encoder_after_smotenc():
    """Used after SMOTE-NC: numeric features standardized, categories one-hot encoded (0/1)."""
    return ColumnTransformer([
        ('num', StandardScaler(), NUM_AFTER_FE),
        ('cat', OneHotEncoder(categories=[CATEGORIES[c] for c in CAT_BASE], drop='first',
                              sparse_output=False, handle_unknown='ignore'), CAT_BASE)],
        verbose_feature_names_out=False)


NC_CONT = CONT_BASE                  # interpolated by SMOTE-NC
NC_CAT = BIN_BASE + CAT_BASE         # treated as categories by SMOTE-NC


def smotenc_resample(X, y, cleaner=None, k_neighbors=5, random_state=RANDOM_STATE):
    """SMOTE-NC on the original predictors.
    Continuous variables are standardized for the neighbor search and returned to their original
    units afterwards. Optional ENN or Tomek-link cleaning is applied in the space of standardized
    continuous variables and one-hot encoded categories. Constructed features are added later by
    the pipeline."""
    X = pd.DataFrame(X).reset_index(drop=True)
    y = pd.Series(y).reset_index(drop=True)
    cols = NC_CONT + NC_CAT
    sc = StandardScaler().fit(X[NC_CONT])
    oe = OrdinalEncoder(categories=[sorted(X_all[c].astype(str).unique().tolist()) for c in NC_CAT])
    Z = np.hstack([sc.transform(X[NC_CONT]), oe.fit_transform(X[NC_CAT].astype(str))])
    cat_idx = list(range(len(NC_CONT), len(cols)))
    sm = SMOTENC(categorical_features=cat_idx, k_neighbors=k_neighbors,
                 sampling_strategy='auto', random_state=random_state)
    Zr, yr = sm.fit_resample(Z, y)
    if cleaner is not None:
        oh = OneHotEncoder(sparse_output=False, handle_unknown='ignore').fit(Zr[:, cat_idx])
        D = np.hstack([Zr[:, :len(NC_CONT)], oh.transform(Zr[:, cat_idx])])
        cl = (EditedNearestNeighbours(sampling_strategy='all') if cleaner == 'enn'
              else TomekLinks(sampling_strategy='all'))
        cl.fit_resample(D, yr)
        keep = cl.sample_indices_
        Zr, yr = Zr[keep], np.asarray(yr)[keep]
    out = pd.DataFrame(sc.inverse_transform(Zr[:, :len(NC_CONT)]), columns=NC_CONT)
    dec = oe.inverse_transform(Zr[:, cat_idx])
    for j, c in enumerate(NC_CAT):
        out[c] = dec[:, j]
    for c in BIN_BASE:
        out[c] = out[c].astype(int)
    return out[BASE_FEATURES], np.asarray(yr).astype(int)


def make_sampler(condition):
    if condition in ('None', 'None+CW'):
        return None
    if condition == 'SMOTE':
        return SMOTE(sampling_strategy='auto', k_neighbors=5, random_state=RANDOM_STATE)
    if condition == 'SMOTE-ENN':     # ENN: 3 neighbors, removes examples of both classes
        return SMOTEENN(smote=SMOTE(sampling_strategy='auto', k_neighbors=5, random_state=RANDOM_STATE),
                        random_state=RANDOM_STATE)
    if condition == 'SMOTETomek':    # both members of each Tomek link are removed
        return SMOTETomek(smote=SMOTE(sampling_strategy='auto', k_neighbors=5, random_state=RANDOM_STATE),
                          random_state=RANDOM_STATE)
    cleaner = {'SMOTENC': None, 'SMOTENC-ENN': 'enn', 'SMOTENC-Tomek': 'tomek'}[condition]
    return FunctionSampler(func=smotenc_resample, validate=False,
                           kw_args={'cleaner': cleaner, 'random_state': RANDOM_STATE})


def make_model(algo):
    if algo == 'Random Forest':
        return RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=1)
    if algo == 'AdaBoost':
        return AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=1, random_state=RANDOM_STATE),
                                  random_state=RANDOM_STATE)
    if algo == 'XGBoost':
        return XGBClassifier(random_state=RANDOM_STATE, eval_metric='logloss', tree_method='hist',
                             n_jobs=1, verbosity=0)
    raise ValueError(algo)


def build_pipeline(condition, algo, model=None):
    model = make_model(algo) if model is None else model
    sampler = make_sampler(condition)
    if condition.startswith('SMOTENC'):
        steps = [('impute', bmi_imputer()), ('resample', sampler),
                 ('fe', FunctionTransformer(add_engineered_features)),
                 ('encode', encoder_after_smotenc()), ('clf', model)]
    else:
        steps = [('impute', bmi_imputer()), ('fe', FunctionTransformer(add_engineered_features)),
                 ('encode', encoder_onehot_scaled())]
        if sampler is not None:
            steps.append(('resample', sampler))
        steps.append(('clf', model))
    return ImbPipeline(steps)


NEG_POS_RATIO = float((y_train == 0).sum() / (y_train == 1).sum())   # training partition only
RUN_LOG['train_neg_pos_ratio'] = round(NEG_POS_RATIO, 4)


def param_grid(condition, algo, weighting='none', extended=False):
    """Search space (Table 3).
    weighting='none'     : no class weights when the training data are resampled (main analysis)
    weighting='original' : class weights added to resampling (sensitivity analysis)
    extended=True        : wider grids (sensitivity analysis)
    The 'None+CW' condition always tunes class weights."""
    cost_sensitive = (condition == 'None+CW') or (weighting == 'original' and condition != 'None')
    if algo == 'Random Forest':
        g = ({'clf__n_estimators': [100, 200], 'clf__max_depth': [6, 8, 10]} if not extended else
             {'clf__n_estimators': [100, 200, 300], 'clf__max_depth': [3, 4, 6, 8, 10, None],
              'clf__min_samples_leaf': [1, 5]})
        g['clf__class_weight'] = ['balanced', {0: 1, 1: 2}, {0: 1, 1: 3}] if cost_sensitive else [None]
    elif algo == 'AdaBoost':
        g = ({'clf__n_estimators': [50, 100, 150, 200], 'clf__learning_rate': [0.03, 0.05, 0.1, 0.2],
              'clf__estimator__max_depth': [1, 2]} if not extended else
             {'clf__n_estimators': [50, 100, 200, 300], 'clf__learning_rate': [0.01, 0.05, 0.2, 0.5, 1.0],
              'clf__estimator__max_depth': [1, 2, 3]})
        g['clf__estimator__class_weight'] = ['balanced'] if cost_sensitive else [None]
    elif algo == 'XGBoost':
        g = ({'clf__n_estimators': [100, 150], 'clf__max_depth': [3, 4, 5],
              'clf__learning_rate': [0.03, 0.05, 0.1]} if not extended else
             {'clf__n_estimators': [50, 100, 200], 'clf__max_depth': [2, 3, 4, 5],
              'clf__learning_rate': [0.01, 0.03, 0.1], 'clf__min_child_weight': [1, 5],
              'clf__subsample': [0.8, 1.0]})
        if condition == 'None+CW':
            g['clf__scale_pos_weight'] = [5, 10, 15, 20, round(NEG_POS_RATIO, 2)]
        elif cost_sensitive:
            g['clf__scale_pos_weight'] = [5, 10, 15, 20]
        else:
            g['clf__scale_pos_weight'] = [1]
    else:
        raise ValueError(algo)
    if FAST_MODE:
        g = {k: v[:1] if len(v) > 1 else v for k, v in g.items()}
    return g


CONFIGS = [(c, a) for c in ALL_CONDITIONS for a in ALGORITHMS]
SEARCH_SPACES = {config_key(c, a): {k: [str(x) for x in v] for k, v in param_grid(c, a).items()}
                 for c, a in CONFIGS}
RUN_LOG['search_spaces'] = SEARCH_SPACES


# %%
# =============================================================================
# 6. Metrics, threshold selection and statistical tests
# =============================================================================
def point_metrics(y_true, proba, thr):
    y_true = np.asarray(y_true); proba = np.asarray(proba)
    y_pred = (proba >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        'TP': int(tp), 'FN': int(fn), 'FP': int(fp), 'TN': int(tn),
        'Accuracy %': 100 * (tp + tn) / len(y_true),
        'Recall %': 100 * tp / (tp + fn) if (tp + fn) else 0.0,
        'Specificity %': 100 * tn / (tn + fp) if (tn + fp) else 0.0,
        'Precision %': 100 * tp / (tp + fp) if (tp + fp) else 0.0,
        'F1-Score %': 100 * f1_score(y_true, y_pred, zero_division=0),
        'ROC-AUC %': 100 * roc_auc_score(y_true, proba),
        'PR-AUC %': 100 * average_precision_score(y_true, proba),
        'Brier': brier_score_loss(y_true, proba),
    }


def select_threshold(y_true, proba, recall_min=RECALL_MIN):
    """Threshold with the highest F1 among those with recall >= recall_min (ties: lowest threshold).
    Applied to out-of-fold training predictions only."""
    y_true = np.asarray(y_true); proba = np.asarray(proba)
    P = y_true.sum()
    best_t, best_f1 = None, -1.0
    for t in THRESH_GRID:
        yp = proba >= t
        tp = np.sum(yp & (y_true == 1)); fp = np.sum(yp & (y_true == 0))
        rec = tp / P if P else 0.0
        if rec >= recall_min:
            f = 2 * tp / (2 * tp + fp + (P - tp)) if tp else 0.0
            if f > best_f1:
                best_t, best_f1 = float(t), f
    if best_t is not None:
        return best_t, 'OK'
    return 0.50, 'FALLBACK (0.50)'


def stratified_boot_indices(y, n_boot, seed):
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    for _ in range(n_boot):
        yield np.concatenate([rng.choice(pos, len(pos), replace=True),
                              rng.choice(neg, len(neg), replace=True)])


BOOT_KEYS = ['Accuracy %', 'Recall %', 'Specificity %', 'Precision %', 'F1-Score %', 'ROC-AUC %',
             'PR-AUC %', 'Brier']


def bootstrap_ci(y_true, proba, thr, n_boot=N_BOOT, seed=RANDOM_STATE):
    """Percentile 95% CI from a stratified bootstrap of the test set."""
    y_true = np.asarray(y_true); proba = np.asarray(proba)
    rows = [point_metrics(y_true[i], proba[i], thr)
            for i in stratified_boot_indices(y_true, n_boot, seed)]
    b = pd.DataFrame(rows)
    return {k: (float(np.percentile(b[k], 2.5)), float(np.percentile(b[k], 97.5))) for k in BOOT_KEYS}


def wilson_ci(k, n, alpha=0.05):
    if n == 0:
        return (np.nan, np.nan)
    z = stats.norm.ppf(1 - alpha / 2)
    p = k / n
    den = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return (100 * (c - h), 100 * (c + h))


def _midrank(x):
    J = np.argsort(x); Z = x[J]; N = len(x); T = np.zeros(N, dtype=float); i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    T2 = np.empty(N, dtype=float); T2[J] = T
    return T2


def _fast_delong(preds_sorted, m):
    n = preds_sorted.shape[1] - m
    pos, neg = preds_sorted[:, :m], preds_sorted[:, m:]
    k = preds_sorted.shape[0]
    tx = np.array([_midrank(pos[r]) for r in range(k)])
    ty = np.array([_midrank(neg[r]) for r in range(k)])
    tz = np.array([_midrank(preds_sorted[r]) for r in range(k)])
    aucs = tz[:, :m].sum(axis=1) / m / n - (m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    return aucs, np.atleast_2d(np.cov(v01)) / m + np.atleast_2d(np.cov(v10)) / n


def delong_test(y_true, p1, p2):
    """DeLong test for two correlated ROC curves (fast algorithm of Sun and Xu)."""
    y_true = np.asarray(y_true)
    order = np.argsort(-y_true, kind='mergesort')
    m = int(y_true.sum())
    preds = np.vstack([np.asarray(p1), np.asarray(p2)])[:, order]
    aucs, cov = _fast_delong(preds, m)
    diff = aucs[0] - aucs[1]
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    z = diff / np.sqrt(var) if var > 0 else 0.0
    return float(diff), float(2 * stats.norm.sf(abs(z)))


def mcnemar_exact(y_true, pred1, pred2):
    c1 = (np.asarray(pred1) == np.asarray(y_true)); c2 = (np.asarray(pred2) == np.asarray(y_true))
    b = int(np.sum(c1 & ~c2)); c = int(np.sum(~c1 & c2))
    p = stats.binomtest(min(b, c), b + c, 0.5).pvalue if (b + c) > 0 else 1.0
    return b, c, float(p)


def paired_bootstrap_delta(y_true, p1, p2, metric, n_boot=N_BOOT, seed=RANDOM_STATE):
    """Difference in ROC-AUC ('roc') or PR-AUC ('pr') with a paired stratified bootstrap
    (95% CI and two-sided p-value, (count + 1) / (B + 1))."""
    y_true = np.asarray(y_true); p1 = np.asarray(p1); p2 = np.asarray(p2)
    f = roc_auc_score if metric == 'roc' else average_precision_score
    obs = f(y_true, p1) - f(y_true, p2)
    d = np.array([f(y_true[i], p1[i]) - f(y_true[i], p2[i])
                  for i in stratified_boot_indices(y_true, n_boot, seed)])
    lo, hi = np.percentile(d, [2.5, 97.5])
    p = min(1.0, 2 * min((np.sum(d <= 0) + 1) / (len(d) + 1), (np.sum(d >= 0) + 1) / (len(d) + 1)))
    return 100 * obs, 100 * lo, 100 * hi, float(p)


def holm(pvals):
    p = np.asarray(pvals, dtype=float); n = len(p); order = np.argsort(p)
    adj = np.empty(n); running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (n - rank) * p[i]))
        adj[i] = running
    return adj


def corrected_resampled_t(a, b, n_train, n_test):
    """Corrected resampled t-test of Nadeau and Bengio for repeated cross-validation."""
    d = np.asarray(a) - np.asarray(b); J = len(d)
    var = np.var(d, ddof=1)
    if var == 0:
        return float(np.mean(d)), 1.0
    t = np.mean(d) / np.sqrt((1.0 / J + n_test / n_train) * var)
    return float(np.mean(d)), float(2 * stats.t.sf(abs(t), J - 1))


def friedman_nemenyi(wide):
    """Friedman test and Nemenyi critical difference with folds as blocks (higher = better)."""
    stat, p = stats.friedmanchisquare(*[wide[c].values for c in wide.columns])
    ranks = wide.rank(axis=1, ascending=False).mean().sort_values()
    k, N = wide.shape[1], wide.shape[0]
    q = stats.studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2)
    cd = q * np.sqrt(k * (k + 1) / (6.0 * N))
    return {'chi2': float(stat), 'p': float(p), 'k': int(k), 'N_folds': int(N),
            'nemenyi_CD': float(cd), 'mean_ranks': ranks.round(3).to_dict()}


def ci_str(row, k, nd=2):
    return f'{row[k]:.{nd}f} [{row[k + " CI low"]:.{nd}f}–{row[k + " CI high"]:.{nd}f}]'


# %%
# =============================================================================
# 7. Baseline: default hyperparameters at a threshold of 0.50 (Table 5)
#    Descriptive only; not used for any tuning, threshold or selection decision.
# =============================================================================
DEFAULT_MODELS = {
    'Random Forest': lambda: RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=1),
    'AdaBoost': lambda: AdaBoostClassifier(n_estimators=100, random_state=RANDOM_STATE),
    'XGBoost': lambda: XGBClassifier(n_estimators=100, random_state=RANDOM_STATE, eval_metric='logloss',
                                     tree_method='hist', n_jobs=1, verbosity=0)}
baseline_rows = []
for c in ['None'] + RESAMPLED:
    for a in ALGORITHMS:
        pipe = build_pipeline(c, a, model=DEFAULT_MODELS[a]())
        pipe.fit(X_train, y_train)
        m = point_metrics(y_test, pipe.predict_proba(X_test)[:, 1], 0.50)
        baseline_rows.append({'Condition': TABLE_LABEL.get(c, c), 'Algorithm': a, **m})
        print(f'[Baseline] {c:12s} {a:13s} Recall {m["Recall %"]:.2f}  ROC-AUC {m["ROC-AUC %"]:.2f}')
df_baseline = pd.DataFrame(baseline_rows)
df_baseline.to_csv(os.path.join(TAB_DIR, 'baseline_full.csv'), index=False, encoding='utf-8-sig')
table5 = df_baseline[['Condition', 'Algorithm']].copy()
for col in ['Accuracy %', 'Recall %', 'Specificity %', 'Precision %', 'F1-Score %', 'ROC-AUC %', 'PR-AUC %']:
    table5[col] = df_baseline[col].map(lambda v: f'{v:.2f}')
table5['Brier'] = df_baseline['Brier'].map(lambda v: f'{v:.4f}')
table5['TP/FN/FP/TN'] = df_baseline.apply(lambda r: f'{r.TP}/{r.FN}/{r.FP}/{r.TN}', axis=1)
table5.to_csv(os.path.join(TAB_DIR, 'table5_baseline.csv'), index=False, encoding='utf-8-sig')
display(table5)


# %%
# =============================================================================
# 8. Tuned models: grid search, out-of-fold threshold, single test evaluation
# =============================================================================
cv_tune = StratifiedKFold(n_splits=CV_FOLDS_TUNING, shuffle=True, random_state=RANDOM_STATE)
cv_thr = StratifiedKFold(n_splits=CV_FOLDS_THRESHOLD, shuffle=True, random_state=RANDOM_STATE + 1)


def _ckpt_path(tag, key):
    safe = re.sub(r'[^A-Za-z0-9]+', '_', f'{tag}_{key}_fast{int(FAST_MODE)}')
    return os.path.join(CKPT_DIR, safe + '.joblib')


def run_config(condition, algo, weighting='none', extended=False, tag='main'):
    """Tune the whole pipeline by cross-validation, choose the threshold from out-of-fold training
    predictions, refit on the full training partition and evaluate once on the test partition."""
    key = config_key(condition, algo)
    path = _ckpt_path(tag, key)
    if RESUME and os.path.exists(path):
        return joblib.load(path)
    t0 = time.time()
    grid = param_grid(condition, algo, weighting=weighting, extended=extended)
    gs = GridSearchCV(build_pipeline(condition, algo), grid,
                      scoring={'roc_auc': 'roc_auc', 'average_precision': 'average_precision'},
                      refit='roc_auc', cv=cv_tune, n_jobs=N_JOBS, error_score='raise')
    gs.fit(X_train, y_train)
    best = gs.best_estimator_
    bi = gs.best_index_
    oof = cross_val_predict(clone(best), X_train, y_train, cv=cv_thr, method='predict_proba',
                            n_jobs=N_JOBS)[:, 1]
    thr, status = select_threshold(y_train, oof)
    oof_m = point_metrics(y_train, oof, thr)
    proba = best.predict_proba(X_test)[:, 1]
    m = point_metrics(y_test, proba, thr)
    ci = bootstrap_ci(y_test, proba, thr)
    rec_w = wilson_ci(m['TP'], m['TP'] + m['FN'])
    spe_w = wilson_ci(m['TN'], m['TN'] + m['FP'])
    bp = {k: (str(v) if not isinstance(v, (int, float, str, type(None))) else v)
          for k, v in gs.best_params_.items()}
    on_edge = [k for k, v in gs.best_params_.items()
               if len(grid[k]) > 1 and v in (grid[k][0], grid[k][-1])]
    row = {
        'Condition key': condition, 'Condition': TABLE_LABEL.get(condition, condition),
        'Algorithm': algo, 'Config': key,
        'Main analysis': condition in MAIN_CONDITIONS, 'Resampled': condition in RESAMPLED,
        'CV ROC-AUC %': 100 * gs.cv_results_['mean_test_roc_auc'][bi],
        'CV ROC-AUC SD %': 100 * gs.cv_results_['std_test_roc_auc'][bi],
        'CV PR-AUC %': 100 * gs.cv_results_['mean_test_average_precision'][bi],
        'Threshold': thr, 'Threshold status': status,
        'OOF Recall %': oof_m['Recall %'], 'OOF Specificity %': oof_m['Specificity %'],
        **m,
        **{f'{k} CI low': v[0] for k, v in ci.items()},
        **{f'{k} CI high': v[1] for k, v in ci.items()},
        'Recall Wilson low': rec_w[0], 'Recall Wilson high': rec_w[1],
        'Specificity Wilson low': spe_w[0], 'Specificity Wilson high': spe_w[1],
        'Best params on grid edge': ';'.join(on_edge),
        'Seconds': round(time.time() - t0, 1)}
    out = {'row': row, 'proba': proba, 'pred': (proba >= thr).astype(int), 'best': best, 'best_params': bp}
    joblib.dump(out, path)
    return out


tuned_rows, best_params, test_proba, test_pred, fitted = [], {}, {}, {}, {}
T0 = time.time()
for i, (c, a) in enumerate(CONFIGS, 1):
    res = run_config(c, a)
    r = res['row']; key = r['Config']
    tuned_rows.append(r); best_params[key] = res['best_params']
    test_proba[key] = res['proba']; test_pred[key] = res['pred']; fitted[key] = res['best']
    print(f'[Tuned {i:2d}/{len(CONFIGS)}] {key:28s} CV ROC-AUC {r["CV ROC-AUC %"]:.2f} | thr {r["Threshold"]:.3f} '
          f'({r["Threshold status"]}) | test Recall {r["Recall %"]:.2f} Spec {r["Specificity %"]:.2f} '
          f'ROC-AUC {r["ROC-AUC %"]:.2f} PR-AUC {r["PR-AUC %"]:.2f}')
print(f'Tuned models finished in {(time.time() - T0) / 60:.1f} min')

df_tuned = pd.DataFrame(tuned_rows)
df_tuned.to_csv(os.path.join(TAB_DIR, 'tuned_models_full.csv'), index=False, encoding='utf-8-sig')
RUN_LOG['best_params'] = best_params

# Model selection from cross-validation only (main analysis, recall constraint met on OOF predictions)
cand = df_tuned[df_tuned['Main analysis'] & (df_tuned['Threshold status'] == 'OK')]
cand = cand.sort_values(['CV ROC-AUC %', 'CV PR-AUC %'], ascending=False)
SELECTED = cand.iloc[0]['Config']
REFERENCE = cand[cand['Resampled']].iloc[0]['Config']      # best resampled configuration
RUN_LOG['selected_model'] = SELECTED
RUN_LOG['reference_model_best_resampled'] = REFERENCE
print('\nSelected model (highest CV ROC-AUC):', SELECTED)
print('Best resampled configuration (reference for paired tests):', REFERENCE)

main_tuned = df_tuned[df_tuned['Main analysis']].copy()
main_tuned['order_c'] = main_tuned['Condition key'].map(MAIN_CONDITIONS.index)
main_tuned['order_a'] = main_tuned['Algorithm'].map(ALGORITHMS.index)
main_tuned = main_tuned.sort_values(['order_c', 'order_a'])

# Table 3: search space
table3 = pd.DataFrame([{'Config': pretty(k), **v} for k, v in SEARCH_SPACES.items() if is_main(k)])
table3.to_csv(os.path.join(TAB_DIR, 'table3_search_space.csv'), index=False, encoding='utf-8-sig')

# Table 4: selected hyperparameters
SHORT = {'clf__max_depth': 'max_depth', 'clf__n_estimators': 'n_estimators', 'clf__class_weight': 'class_weight',
         'clf__estimator__max_depth': 'base max_depth', 'clf__learning_rate': 'learning_rate',
         'clf__estimator__class_weight': 'base class_weight', 'clf__scale_pos_weight': 'scale_pos_weight'}
ORDER4 = {'Random Forest': ['clf__max_depth', 'clf__n_estimators', 'clf__class_weight'],
          'AdaBoost': ['clf__estimator__max_depth', 'clf__learning_rate', 'clf__n_estimators',
                       'clf__estimator__class_weight'],
          'XGBoost': ['clf__max_depth', 'clf__learning_rate', 'clf__n_estimators', 'clf__scale_pos_weight']}
table4_rows = []
for c in MAIN_CONDITIONS:
    row = {'Condition': TABLE_LABEL.get(c, c)}
    for a in ALGORITHMS:
        bp = best_params[config_key(c, a)]
        row[f'{a} ({", ".join(SHORT[p] for p in ORDER4[a])})'] = ', '.join(str(bp.get(p)) for p in ORDER4[a])
    table4_rows.append(row)
pd.DataFrame(table4_rows).to_csv(os.path.join(TAB_DIR, 'table4_selected_hyperparameters.csv'), index=False, encoding='utf-8-sig')
pd.DataFrame([{'Config': k, **v} for k, v in best_params.items()]).to_csv(
    os.path.join(TAB_DIR, 'best_params_all_configs.csv'), index=False, encoding='utf-8-sig')

# Table 6: tuned models at frozen thresholds
table6 = pd.DataFrame([{
    'Condition': r['Condition'], 'Algorithm': r['Algorithm'], 'Threshold': f'{r["Threshold"]:.3f}',
    'Threshold status': r['Threshold status'],
    'TP/FN/FP/TN': f'{r["TP"]}/{r["FN"]}/{r["FP"]}/{r["TN"]}',
    'Recall % [95% CI]': ci_str(r, 'Recall %'),
    'Specificity %': f'{r["Specificity %"]:.2f}', 'Precision %': f'{r["Precision %"]:.2f}',
    'F1-score %': f'{r["F1-Score %"]:.2f}',
    'CV ROC-AUC % (mean ± SD)': f'{r["CV ROC-AUC %"]:.2f} ± {r["CV ROC-AUC SD %"]:.2f}'}
    for _, r in main_tuned.iterrows()])
table6.to_csv(os.path.join(TAB_DIR, 'table6_tuned_models.csv'), index=False, encoding='utf-8-sig')

# Supplementary: CIs for every test metric
supp_ci = pd.DataFrame([{
    'Condition': r['Condition'], 'Algorithm': r['Algorithm'],
    **{f'{k} [95% CI]': ci_str(r, k) for k in ['Accuracy %', 'Recall %', 'Specificity %', 'Precision %',
                                               'F1-Score %', 'ROC-AUC %', 'PR-AUC %']},
    'Brier [95% CI]': ci_str(r, 'Brier', 4),
    'Recall Wilson 95% CI': f'[{r["Recall Wilson low"]:.2f}–{r["Recall Wilson high"]:.2f}]',
    'Specificity Wilson 95% CI': f'[{r["Specificity Wilson low"]:.2f}–{r["Specificity Wilson high"]:.2f}]'}
    for _, r in main_tuned.iterrows()])
supp_ci.to_csv(os.path.join(TAB_DIR, 'supplementary_test_metrics_ci.csv'), index=False, encoding='utf-8-sig')
display(table6)


# %%
# =============================================================================
# 9. Paired comparisons on the test partition (Holm adjustment within each family)
# =============================================================================
# Family 1: reference (best resampled configuration) vs the other 14 main configurations
pair_rows = []
for key in [k for k in test_proba if is_main(k) and k != REFERENCE]:
    d_auc, p_delong = delong_test(y_test, test_proba[REFERENCE], test_proba[key])
    d_roc, lo_roc, hi_roc, p_roc = paired_bootstrap_delta(y_test, test_proba[REFERENCE], test_proba[key], 'roc')
    d_pr, lo_pr, hi_pr, p_pr = paired_bootstrap_delta(y_test, test_proba[REFERENCE], test_proba[key], 'pr')
    b, c, p_mc = mcnemar_exact(y_test, test_pred[REFERENCE], test_pred[key])
    pair_rows.append({'Reference': REFERENCE, 'Comparator': key,
                      'Delta ROC-AUC (pp)': 100 * d_auc, 'DeLong p': p_delong,
                      'Delta ROC-AUC boot 95% CI': f'[{lo_roc:.2f}, {hi_roc:.2f}]', 'Boot p (ROC)': p_roc,
                      'Delta PR-AUC (pp)': d_pr, 'Delta PR-AUC boot 95% CI': f'[{lo_pr:.2f}, {hi_pr:.2f}]',
                      'Boot p (PR)': p_pr, 'McNemar b (reference correct only)': b,
                      'McNemar c (comparator correct only)': c, 'McNemar exact p': p_mc})
df_pairs = pd.DataFrame(pair_rows)
for col in ['DeLong p', 'Boot p (ROC)', 'Boot p (PR)', 'McNemar exact p']:
    df_pairs[col + ' (Holm)'] = holm(df_pairs[col].values)
df_pairs.to_csv(os.path.join(TAB_DIR, 'paired_tests_vs_reference.csv'), index=False, encoding='utf-8-sig')

# Family 2: within each algorithm, 7 comparisons of imbalance-handling conditions
within_rows = []
for a in ALGORITHMS:
    for c1, c2 in WITHIN_PAIRS:
        k1, k2 = config_key(c1, a), config_key(c2, a)
        d, p = delong_test(y_test, test_proba[k1], test_proba[k2])
        dp, lo, hi, pp = paired_bootstrap_delta(y_test, test_proba[k1], test_proba[k2], 'pr')
        within_rows.append({'Algorithm': a, 'A': c1, 'B': c2, 'Delta ROC-AUC (pp)': 100 * d, 'DeLong p': p,
                            'Delta PR-AUC (pp)': dp, 'PR boot 95% CI': f'[{lo:.2f}, {hi:.2f}]',
                            'Boot p (PR)': pp})
df_within = pd.DataFrame(within_rows)
df_within['DeLong p (Holm)'] = holm(df_within['DeLong p'].values)
df_within['Boot p (PR) (Holm)'] = holm(df_within['Boot p (PR)'].values)
df_within.to_csv(os.path.join(TAB_DIR, 'paired_tests_within_algorithm.csv'), index=False, encoding='utf-8-sig')


# %%
# =============================================================================
# 10. Repeated stratified cross-validation on all records (stability analysis)
#     Hyperparameters fixed at the values selected in Section 8. In each outer fold, preprocessing
#     and resampling are fitted on the outer training part, the threshold is chosen from inner
#     out-of-fold predictions, and performance is measured on the outer test part.
# =============================================================================
rcv = RepeatedStratifiedKFold(n_splits=RCV_SPLITS, n_repeats=RCV_REPEATS, random_state=RANDOM_STATE)
rcv_rows = []
T0 = time.time()
for fold_id, (tr, te) in enumerate(rcv.split(X_all, y_all)):
    fold_ckpt = _ckpt_path('rcv', f'fold{fold_id}_{len(fitted)}configs')
    if RESUME and os.path.exists(fold_ckpt):
        rcv_rows.extend(joblib.load(fold_ckpt))
        continue
    fold_rows = []
    Xtr_f, Xte_f = X_all.iloc[tr].reset_index(drop=True), X_all.iloc[te].reset_index(drop=True)
    ytr_f, yte_f = y_all.iloc[tr].reset_index(drop=True), y_all.iloc[te].reset_index(drop=True)
    inner = StratifiedKFold(n_splits=INNER_THRESH_FOLDS_RCV, shuffle=True, random_state=RANDOM_STATE + fold_id)
    for key, est in fitted.items():
        pipe = clone(est)
        oof = cross_val_predict(pipe, Xtr_f, ytr_f, cv=inner, method='predict_proba', n_jobs=N_JOBS)[:, 1]
        thr, status = select_threshold(ytr_f, oof)
        pipe.fit(Xtr_f, ytr_f)
        m = point_metrics(yte_f, pipe.predict_proba(Xte_f)[:, 1], thr)
        fold_rows.append({'Fold': fold_id, 'Config': key, 'Threshold': thr, 'Status': status, **m})
    joblib.dump(fold_rows, fold_ckpt)
    rcv_rows.extend(fold_rows)
    print(f'[Repeated CV] fold {fold_id + 1}/{RCV_SPLITS * RCV_REPEATS} '
          f'({(time.time() - T0) / 60:.1f} min elapsed)')
df_rcv = pd.DataFrame(rcv_rows)
df_rcv.to_csv(os.path.join(TAB_DIR, 'repeated_cv_per_fold.csv'), index=False, encoding='utf-8-sig')

SUMMARY_METRICS = ['ROC-AUC %', 'PR-AUC %', 'Recall %', 'Specificity %', 'Precision %', 'F1-Score %', 'Brier']
n_folds = df_rcv['Fold'].nunique()
rcv_summary = []
for key, g in df_rcv.groupby('Config'):
    row = {'Config': key, 'Folds': len(g)}
    for mtr in SUMMARY_METRICS:
        mu, sd = g[mtr].mean(), g[mtr].std(ddof=1)
        h = stats.t.ppf(0.975, len(g) - 1) * sd / np.sqrt(len(g))
        nd = 4 if mtr == 'Brier' else 2
        row[f'{mtr} mean'] = mu; row[f'{mtr} SD'] = sd
        row[f'{mtr} 95% CI'] = f'[{mu - h:.{nd}f}, {mu + h:.{nd}f}]'
    row['Folds meeting recall target (%)'] = 100 * np.mean(g['Recall %'] >= 100 * RECALL_MIN)
    rcv_summary.append(row)
df_rcv_sum = pd.DataFrame(rcv_summary).sort_values('ROC-AUC % mean', ascending=False)
df_rcv_sum.to_csv(os.path.join(TAB_DIR, 'repeated_cv_summary.csv'), index=False, encoding='utf-8-sig')

rcv_main = df_rcv[df_rcv['Config'].map(is_main)]
n_te = len(y_all) // RCV_SPLITS; n_tr = len(y_all) - n_te

# Friedman-Nemenyi over the 15 main configurations (descriptive; folds are not independent)
FRIEDMAN = {mtr: friedman_nemenyi(rcv_main.pivot(index='Fold', columns='Config', values=mtr))
            for mtr in ['ROC-AUC %', 'PR-AUC %']}
RUN_LOG['friedman_nemenyi'] = FRIEDMAN

# Corrected resampled t-test: reference vs the other 14 main configurations
nb_rows = []
for mtr in ['ROC-AUC %', 'PR-AUC %']:
    wide = rcv_main.pivot(index='Fold', columns='Config', values=mtr)
    for key in wide.columns:
        if key != REFERENCE:
            md, p = corrected_resampled_t(wide[REFERENCE], wide[key], n_tr, n_te)
            nb_rows.append({'Metric': mtr, 'Reference': REFERENCE, 'Comparator': key,
                            'Mean diff (pp)': md, 'p': p})
df_nb = pd.DataFrame(nb_rows)
df_nb['p (Holm, per metric)'] = df_nb.groupby('Metric')['p'].transform(lambda s: holm(s.values))
df_nb.to_csv(os.path.join(TAB_DIR, 'repeated_cv_tests_vs_reference.csv'), index=False, encoding='utf-8-sig')

# Corrected resampled t-test: within-algorithm comparisons (ROC-AUC, PR-AUC, Brier)
nbw_rows = []
for mtr in ['ROC-AUC %', 'PR-AUC %', 'Brier']:
    wide = df_rcv.pivot(index='Fold', columns='Config', values=mtr)
    for a in ALGORITHMS:
        for c1, c2 in WITHIN_PAIRS:
            md, p = corrected_resampled_t(wide[config_key(c1, a)], wide[config_key(c2, a)], n_tr, n_te)
            nbw_rows.append({'Metric': mtr, 'Algorithm': a, 'A': c1, 'B': c2, 'Mean diff A-B': md, 'p': p})
df_nbw = pd.DataFrame(nbw_rows)
df_nbw['p (Holm, per metric)'] = df_nbw.groupby('Metric')['p'].transform(lambda s: holm(s.values))
df_nbw.to_csv(os.path.join(TAB_DIR, 'repeated_cv_tests_within_algorithm.csv'), index=False, encoding='utf-8-sig')

# Table 7: threshold-independent performance (test set and repeated CV)
rs = df_rcv_sum.set_index('Config')
table7 = pd.DataFrame([{
    'Condition': r['Condition'], 'Algorithm': r['Algorithm'],
    'Test ROC-AUC % [95% CI]': ci_str(r, 'ROC-AUC %'), 'Test PR-AUC % [95% CI]': ci_str(r, 'PR-AUC %'),
    'Test Brier': f'{r["Brier"]:.4f}',
    'Repeated-CV ROC-AUC % (mean ± SD)': f'{rs.loc[r["Config"], "ROC-AUC % mean"]:.2f} ± '
                                         f'{rs.loc[r["Config"], "ROC-AUC % SD"]:.2f}',
    'Repeated-CV PR-AUC % (mean ± SD)': f'{rs.loc[r["Config"], "PR-AUC % mean"]:.2f} ± '
                                        f'{rs.loc[r["Config"], "PR-AUC % SD"]:.2f}',
    'Repeated-CV Brier': f'{rs.loc[r["Config"], "Brier mean"]:.4f}'}
    for _, r in main_tuned.iterrows()])
table7.to_csv(os.path.join(TAB_DIR, 'table7_threshold_independent.csv'), index=False, encoding='utf-8-sig')
display(table7)


# %%
# =============================================================================
# 11. Selected model and main alternatives (Table 8)
# =============================================================================
best_rcv = df_rcv_sum[df_rcv_sum['Config'].map(is_main)].iloc[0]['Config']
best_tomek = cand[cand['Condition key'] == 'SMOTETomek'].iloc[0]['Config']
role = {}
for k, lab in [(SELECTED, 'selected (highest CV ROC-AUC)'), (best_rcv, 'highest repeated-CV ROC-AUC'),
               (REFERENCE, 'best resampled'), (best_tomek, 'best SMOTETomek')]:
    role[k] = f'{role[k]}; {lab}' if k in role else lab
t8_keys = list(role)
tt = df_tuned.set_index('Config')
table8 = pd.DataFrame([{
    'Configuration': pretty(k), 'Role': role[k], 'Threshold': f'{tt.loc[k, "Threshold"]:.3f}',
    'TP/FN/FP/TN': f'{tt.loc[k, "TP"]}/{tt.loc[k, "FN"]}/{tt.loc[k, "FP"]}/{tt.loc[k, "TN"]}',
    'Recall % [95% CI]': ci_str(tt.loc[k], 'Recall %'),
    'Specificity %': f'{tt.loc[k, "Specificity %"]:.2f}', 'Precision %': f'{tt.loc[k, "Precision %"]:.2f}',
    'ROC-AUC % [95% CI]': ci_str(tt.loc[k], 'ROC-AUC %'), 'PR-AUC %': f'{tt.loc[k, "PR-AUC %"]:.2f}',
    'Brier': f'{tt.loc[k, "Brier"]:.4f}',
    'Repeated-CV ROC-AUC % (mean ± SD)': f'{rs.loc[k, "ROC-AUC % mean"]:.2f} ± {rs.loc[k, "ROC-AUC % SD"]:.2f}'}
    for k in t8_keys])
table8.to_csv(os.path.join(TAB_DIR, 'table8_selected_and_alternatives.csv'), index=False, encoding='utf-8-sig')
display(table8)


# %%
# =============================================================================
# 12. Robustness analysis: SMOTE after one-hot encoding vs SMOTE-NC
# =============================================================================
wide_roc = df_rcv.pivot(index='Fold', columns='Config', values='ROC-AUC %')
s1_rows = []
for a in ALGORITHMS:
    for ohe, nc in NC_PAIRS:
        k1, k2 = config_key(ohe, a), config_key(nc, a)
        r1, r2 = tt.loc[k1], tt.loc[k2]
        _, p_delong = delong_test(y_test, test_proba[k1], test_proba[k2])
        _, p_rcv = corrected_resampled_t(wide_roc[k1], wide_roc[k2], n_tr, n_te)
        s1_rows.append({
            'Algorithm': a, 'After one-hot encoding': ohe, 'SMOTE-NC variant': nc,
            'Test ROC-AUC % (one-hot)': ci_str(r1, 'ROC-AUC %'), 'Test ROC-AUC % (SMOTE-NC)': ci_str(r2, 'ROC-AUC %'),
            'DeLong p (raw)': p_delong,
            'Test PR-AUC % (one-hot / SMOTE-NC)': f'{r1["PR-AUC %"]:.2f} / {r2["PR-AUC %"]:.2f}',
            'Test recall % (one-hot / SMOTE-NC)': f'{r1["Recall %"]:.2f} / {r2["Recall %"]:.2f}',
            'Test specificity % (one-hot / SMOTE-NC)': f'{r1["Specificity %"]:.2f} / {r2["Specificity %"]:.2f}',
            'Repeated-CV ROC-AUC % (one-hot / SMOTE-NC)': f'{rs.loc[k1, "ROC-AUC % mean"]:.2f} / '
                                                         f'{rs.loc[k2, "ROC-AUC % mean"]:.2f}',
            'Repeated-CV corrected t p (raw)': p_rcv,
            'Repeated-CV PR-AUC % (one-hot / SMOTE-NC)': f'{rs.loc[k1, "PR-AUC % mean"]:.2f} / '
                                                        f'{rs.loc[k2, "PR-AUC % mean"]:.2f}',
            'Repeated-CV Brier (one-hot / SMOTE-NC)': f'{rs.loc[k1, "Brier mean"]:.4f} / '
                                                     f'{rs.loc[k2, "Brier mean"]:.4f}'})
df_s1 = pd.DataFrame(s1_rows)
df_s1['DeLong p (Holm, 9 tests)'] = holm(df_s1['DeLong p (raw)'].values)
df_s1['Repeated-CV p (Holm, 9 tests)'] = holm(df_s1['Repeated-CV corrected t p (raw)'].values)
df_s1.to_csv(os.path.join(TAB_DIR, 'table_robustness_smote_vs_smotenc.csv'), index=False, encoding='utf-8-sig')
display(df_s1)


# %%
# =============================================================================
# 13. Sensitivity analyses
#     (a) class weights added to resampling (9 resampled configurations)
#     (b) wider hyperparameter grids (9 resampled configurations + 3 without resampling)
# =============================================================================
SENS_SETTINGS = [('Class weights + resampling', 'original', False, RESAMPLED),
                 ('Extended grid', 'none', True, ['None'] + RESAMPLED)] if RUN_SENSITIVITY else []
sens_rows, sens_params, sens_space = [], {}, {}
main_by_key = {r_['Config']: r_ for r_ in tuned_rows}
for label, weighting, extended, conditions in SENS_SETTINGS:
    tag = re.sub(r'[^A-Za-z0-9]+', '_', label.lower())
    for c in conditions:
        for a in ALGORITHMS:
            res = run_config(c, a, weighting=weighting, extended=extended, tag=tag)
            row = dict(res['row']); key = row['Config']; base = main_by_key[key]
            d_auc, p_delong = delong_test(y_test, res['proba'], test_proba[key])
            row.update({'Analysis': label,
                        'Delta CV ROC-AUC vs main (pp)': row['CV ROC-AUC %'] - base['CV ROC-AUC %'],
                        'Delta test ROC-AUC vs main (pp)': 100 * d_auc,
                        'DeLong p vs main': p_delong,
                        'Delta test PR-AUC vs main (pp)': row['PR-AUC %'] - base['PR-AUC %'],
                        'Delta specificity vs main (pp)': row['Specificity %'] - base['Specificity %'],
                        'Delta recall vs main (pp)': row['Recall %'] - base['Recall %']})
            sens_rows.append(row)
            sens_params[f'{label} | {key}'] = res['best_params']
            sens_space[f'{label} | {key}'] = {k: [str(x) for x in v] for k, v in
                                              param_grid(c, a, weighting=weighting, extended=extended).items()}
            print(f'[Sensitivity: {label}] {key:28s} CV ROC-AUC {row["CV ROC-AUC %"]:.2f} '
                  f'(main {base["CV ROC-AUC %"]:.2f}) | test ROC-AUC {row["ROC-AUC %"]:.2f}')
if sens_rows:
    df_sens = pd.DataFrame(sens_rows)
    df_sens.to_csv(os.path.join(TAB_DIR, 'sensitivity_full.csv'), index=False, encoding='utf-8-sig')
    pd.DataFrame([{'Analysis | Config': k, **v} for k, v in sens_params.items()]).to_csv(
        os.path.join(TAB_DIR, 'sensitivity_best_params.csv'), index=False, encoding='utf-8-sig')
    pd.DataFrame([{'Analysis | Config': k, **v} for k, v in sens_space.items()]).to_csv(
        os.path.join(TAB_DIR, 'sensitivity_search_spaces.csv'), index=False, encoding='utf-8-sig')
    RUN_LOG['sensitivity_best_params'] = sens_params


# %%
# =============================================================================
# 14. Figures
# =============================================================================
# ---- Figure 2: class distribution of the training partition after each technique ----
def resampled_counts(condition):
    if condition == 'None':
        return Counter(y_train)
    pipe = build_pipeline(condition, 'Random Forest')
    Xi = pipe.named_steps['impute'].fit_transform(X_train)
    if not condition.startswith('SMOTENC'):
        Xi = pipe.named_steps['fe'].fit_transform(Xi)
        Xi = pipe.named_steps['encode'].fit_transform(Xi)
    _, yr = pipe.named_steps['resample'].fit_resample(Xi, y_train)
    return Counter(np.asarray(yr))


counts = {c: resampled_counts(c) for c in ['None'] + RESAMPLED + NC_CONDITIONS}
RUN_LOG['resampled_training_counts'] = {c: {int(k): int(v) for k, v in n.items()} for c, n in counts.items()}
pd.DataFrame([{'Technique': LABEL.get(c, c), 'Non-stroke (0)': n[0], 'Stroke (1)': n[1], 'Total': n[0] + n[1]}
              for c, n in counts.items()]).to_csv(os.path.join(TAB_DIR, 'resampled_training_counts.csv'), index=False, encoding='utf-8-sig')

fig2_cond = ['None'] + RESAMPLED
fig, axes = plt.subplots(1, len(fig2_cond), figsize=(3.2 * len(fig2_cond), 4.2), sharey=True)
ymax = max(max(counts[c].values()) for c in fig2_cond) * 1.15
for ax, c in zip(axes, fig2_cond):
    bars = ax.bar(['Non-stroke', 'Stroke'], [counts[c][0], counts[c][1]],
                  color=[OKABE_ITO[0], OKABE_ITO[1]], edgecolor='black')
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + ymax * 0.01, f'{int(bar.get_height()):,}',
                ha='center', va='bottom', fontsize=10, fontweight='bold')
    ax.set_title(LABEL.get(c, c)); ax.set_ylim(0, ymax)
axes[0].set_ylabel('Training samples (n)')
fig.suptitle(f'Training-set class distribution before and after resampling (n = {len(y_train):,})',
             fontweight='bold')
fig.tight_layout(); save_fig(fig, 'figure2_class_distribution')

# ---- Figure 3 (and supplementary PR-AUC version): test ROC-AUC with bootstrap CI ----
prev = 100 * y_test.mean()
for metric, fname in [('ROC-AUC %', 'figure3_test_rocauc'), ('PR-AUC %', 'supp_figure_test_prauc')]:
    fig, ax = plt.subplots(figsize=(11, 5.4))
    w = 0.8 / len(MAIN_CONDITIONS); x = np.arange(len(ALGORITHMS))
    for i, c in enumerate(MAIN_CONDITIONS):
        sub = main_tuned[main_tuned['Condition key'] == c].set_index('Algorithm').loc[ALGORITHMS]
        yv = sub[metric].values
        err = np.vstack([yv - sub[f'{metric} CI low'].values, sub[f'{metric} CI high'].values - yv])
        ax.bar(x + i * w, yv, w, yerr=err, capsize=3, label=LABEL.get(c, c), color=OKABE_ITO[i],
               edgecolor='black', linewidth=0.6)
        for xi, v, top in zip(x + i * w, yv, sub[f'{metric} CI high'].values):
            ax.text(xi, top + 1.0, f'{v:.2f}', rotation=90, ha='center', va='bottom', fontsize=8)
    ax.set_xticks(x + w * (len(MAIN_CONDITIONS) - 1) / 2); ax.set_xticklabels(ALGORITHMS)
    ax.set_ylabel(f'{metric.replace(" %", "")} on the test set (%)'); ax.set_ylim(0, 110)
    if metric == 'PR-AUC %':
        ax.axhline(prev, ls='--', c='grey', lw=1.2, label=f'Prevalence (no-skill) = {prev:.2f}%')
    else:
        ax.axhline(50, ls='--', c='grey', lw=1.2, label='Chance (50.00%)')
    ax.set_title(f'{metric.replace(" %", "")} by imbalance-handling condition and algorithm (95% bootstrap CI)')
    ax.legend(ncol=3, loc='upper center', bbox_to_anchor=(0.5, -0.1), frameon=False)
    fig.tight_layout(); save_fig(fig, fname)

# ---- Figure 4 (and supplementary PR-AUC and recall versions): repeated-CV distributions ----
rcv_plot = rcv_main.copy(); rcv_plot['Configuration'] = rcv_plot['Config'].map(pretty)
for mtr, fname in [('ROC-AUC %', 'figure4_repeated_cv_rocauc'), ('PR-AUC %', 'supp_figure_repeated_cv_prauc'),
                   ('Recall %', 'supp_figure_repeated_cv_recall')]:
    order = rcv_plot.groupby('Configuration')[mtr].median().sort_values(ascending=False).index
    fig, ax = plt.subplots(figsize=(11, 0.42 * len(order) + 2))
    sns.boxplot(data=rcv_plot, y='Configuration', x=mtr, order=order, color=OKABE_ITO[5], ax=ax, fliersize=2)
    if mtr == 'Recall %':
        ax.axvline(100 * RECALL_MIN, ls='--', c='red', lw=1.2)
    ax.set_title(f'{mtr.replace(" %", "")} across {n_folds} outer folds '
                 f'({RCV_REPEATS}x repeated stratified {RCV_SPLITS}-fold CV)')
    ax.set_xlabel(mtr.replace(' %', ' (%)')); ax.set_ylabel('')
    fig.tight_layout(); save_fig(fig, fname)

# ---- Figure 5: calibration of the best resampled model and the same algorithm without resampling ----
same_algo_none = config_key('None', REFERENCE.split(' + ')[1])
fig, ax = plt.subplots(figsize=(6, 5.5))
for key, col in [(REFERENCE, OKABE_ITO[1]), (same_algo_none, OKABE_ITO[0])]:
    fp_, mp_ = calibration_curve(y_test, test_proba[key], n_bins=8, strategy='quantile')
    ax.plot(mp_, fp_, marker='o', c=col, label=f'{pretty(key)} (Brier {brier_score_loss(y_test, test_proba[key]):.4f})')
ax.plot([0, 1], [0, 1], ls=':', c='grey'); ax.set_xlabel('Mean predicted probability')
ax.set_ylabel('Observed stroke fraction'); ax.set_title('Calibration on the test set (quantile bins)')
ax.legend(fontsize=9); fig.tight_layout(); save_fig(fig, 'figure5_calibration')

# ---- Figure 6: Friedman-Nemenyi mean ranks (ROC-AUC, 15 configurations) ----
fo = FRIEDMAN['ROC-AUC %']
rk = pd.Series(fo['mean_ranks']).sort_values(); rk.index = rk.index.map(pretty)
fig, ax = plt.subplots(figsize=(10, 0.36 * len(rk) + 1.8))
ax.errorbar(rk.values, np.arange(len(rk)), xerr=fo['nemenyi_CD'] / 2, fmt='o', c=OKABE_ITO[0], capsize=3)
ax.set_yticks(np.arange(len(rk))); ax.set_yticklabels(rk.index); ax.invert_yaxis()
ax.set_xlabel('Mean rank across folds (1 = best); bars = ± CD/2')
ax.set_title(f'Friedman chi2 = {fo["chi2"]:.2f}, p = {fo["p"]:.2e}; Nemenyi CD = {fo["nemenyi_CD"]:.2f}')
fig.tight_layout(); save_fig(fig, 'figure6_nemenyi_rocauc')

# ---- Supplementary: test-set metrics of the 15 tuned configurations ----
heat = main_tuned.copy(); heat['Configuration'] = heat['Config'].map(pretty)
heat_cols = ['Recall %', 'Specificity %', 'Precision %', 'F1-Score %', 'ROC-AUC %', 'PR-AUC %', 'Accuracy %']
hd = heat.set_index('Configuration')[heat_cols].sort_values('ROC-AUC %', ascending=False)
hd.columns = [c.replace(' %', ' (%)') for c in hd.columns]
fig, ax = plt.subplots(figsize=(11, 0.45 * len(hd) + 2))
sns.heatmap(hd, annot=True, fmt='.2f', cmap='viridis', linewidths=0.5, cbar_kws={'label': '%'}, ax=ax,
            annot_kws={'fontsize': 9})
ax.set_xlabel(''); ax.set_ylabel(''); ax.set_title('Test-set metrics (tuned models, frozen thresholds)')
ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha='right')
fig.tight_layout(); save_fig(fig, 'supp_figure_test_metrics_heatmap')

# ---- Robustness analysis figure: SMOTE after one-hot encoding vs SMOTE-NC ----
fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))
for ax, metric in zip(axes, ['ROC-AUC %', 'PR-AUC %']):
    w = 0.13; x = np.arange(len(ALGORITHMS)); k = 0
    for j, (ohe, nc) in enumerate(NC_PAIRS):
        for c, hatch in [(ohe, ''), (nc, '//')]:
            sub = df_tuned[df_tuned['Condition key'] == c].set_index('Algorithm').loc[ALGORITHMS]
            yv = sub[metric].values
            err = np.vstack([yv - sub[f'{metric} CI low'].values, sub[f'{metric} CI high'].values - yv])
            ax.bar(x + k * w, yv, w, yerr=err, capsize=2, color=OKABE_ITO[j], hatch=hatch, edgecolor='black',
                   linewidth=0.6, label=c)
            k += 1
    ax.set_xticks(x + w * 2.5); ax.set_xticklabels(ALGORITHMS); ax.set_ylim(0, 100)
    ax.set_ylabel(f'{metric.replace(" %", "")} (%)'); ax.set_title(f'Test {metric.replace(" %", "")} (95% CI)')
    if metric == 'PR-AUC %':
        ax.axhline(prev, ls='--', c='grey', lw=1.0)
axes[1].legend(ncol=3, fontsize=9, loc='upper right')
fig.suptitle('Robustness analysis: SMOTE after one-hot encoding vs SMOTE-NC (hatched)', fontweight='bold')
fig.tight_layout(); save_fig(fig, 'figure_robustness_smote_vs_smotenc')

# ---- Figure 7: ROC and precision-recall curves of the 15 tuned configurations ----
from matplotlib.lines import Line2D
style = {'Random Forest': (0, (5, 2)), 'AdaBoost': '-', 'XGBoost': (0, (1, 1.2))}
colr = {c: OKABE_ITO[i] for i, c in enumerate(MAIN_CONDITIONS)}
with plt.rc_context({'font.size': 9, 'axes.titlesize': 10, 'axes.labelsize': 9, 'xtick.labelsize': 8,
                     'ytick.labelsize': 8, 'legend.fontsize': 8}):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.5))
    for c in MAIN_CONDITIONS:
        for a in ALGORITHMS:
            key = config_key(c, a)
            fpr, tpr, _ = roc_curve(y_test, test_proba[key])
            pr, rc, _ = precision_recall_curve(y_test, test_proba[key])
            axes[0].plot(fpr, tpr, ls=style[a], c=colr[c], lw=1.1, alpha=0.9)
            axes[1].plot(rc, pr, ls=style[a], c=colr[c], lw=1.1, alpha=0.9, drawstyle='steps-post')
    axes[0].plot([0, 1], [0, 1], c='grey', ls=':', lw=1)
    axes[0].set_xlabel('False positive rate (1 \u2212 specificity)'); axes[0].set_ylabel('True positive rate (recall)')
    axes[0].set_title('(a) ROC curves')
    axes[1].axhline(prev / 100, c='grey', ls=':', lw=1)
    axes[1].text(0.02, prev / 100 + 0.012, f'No skill ({prev:.2f}%)', ha='left', va='bottom', fontsize=7.5,
                 color='grey')
    axes[1].axvline(RECALL_MIN, c='black', ls='--', lw=0.7)
    axes[1].text(RECALL_MIN + 0.005, 0.97, f'recall = {RECALL_MIN:.2f}', fontsize=7.5, va='top')
    axes[1].set_xlabel('Recall'); axes[1].set_ylabel('Precision'); axes[1].set_title('(b) Precision\u2013recall curves')
    for ax in axes:
        ax.set_xlim(0, 1); ax.set_ylim(0, 1.0); ax.grid(alpha=0.3)
    h1 = [Line2D([], [], color=colr[c], lw=2, label=LABEL.get(c, c)) for c in MAIN_CONDITIONS]
    h2 = [Line2D([], [], color='black', ls=style[a], lw=1.3, label=a) for a in ALGORITHMS]
    fig.legend(handles=h1, ncol=5, loc='lower center', bbox_to_anchor=(0.5, -0.09), frameon=False,
               title='Condition (color)', title_fontsize=8, columnspacing=1.2, handlelength=1.8)
    fig.legend(handles=h2, ncol=3, loc='lower center', bbox_to_anchor=(0.5, -0.19), frameon=False,
               title='Algorithm (line style)', title_fontsize=8, handlelength=2.6)
    fig.tight_layout(); save_fig(fig, 'figure7_roc_pr_curves')

# ---- Supplementary: confusion matrices of the selected and the best resampled model ----
for tag, key in [('selected', SELECTED), ('best_resampled', REFERENCE)]:
    row = tt.loc[key]
    cm = np.array([[row['TN'], row['FP']], [row['FN'], row['TP']]])
    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    annot = np.array([[f'TN\n{cm[0, 0]}', f'FP\n{cm[0, 1]}'], [f'FN\n{cm[1, 0]}', f'TP\n{cm[1, 1]}']])
    sns.heatmap(cm, annot=annot, fmt='', cmap='Blues', cbar=False, ax=ax, annot_kws={'fontsize': 13},
                xticklabels=['Pred. non-stroke', 'Pred. stroke'], yticklabels=['Actual non-stroke', 'Actual stroke'])
    ax.set_title(f'{pretty(key)}\nthreshold = {row["Threshold"]:.3f}')
    fig.tight_layout(); save_fig(fig, f'supp_figure_confusion_matrix_{tag}')


# %%
# =============================================================================
# 15. Figure 1: research flow (requires the graphviz package and binary)
# =============================================================================
if MAKE_FIGURE1:
    try:
        import graphviz
        g = graphviz.Digraph('flow', format='png')
        g.attr(rankdir='TB', dpi='300', fontname='Helvetica', nodesep='0.35', ranksep='0.4')
        g.attr('node', shape='box', style='rounded,filled', fillcolor='#F2F2F2', fontname='Helvetica',
               fontsize='11')
        g.node('d', 'Kaggle Healthcare Stroke Dataset\n5,110 records; drop id; drop 1 gender = Other\n'
                    '5,109 records (249 stroke, 4.87%)')
        g.node('s', 'Stratified 80:20 split (seed 42)', fillcolor='#DCE9F5')
        g.node('tr', 'Training set\n4,087 (199 stroke)')
        g.node('te', 'Test set\n1,022 (50 stroke)\nlocked until final evaluation', fillcolor='#FBE3D6')
        with g.subgraph(name='cluster_cv') as c:
            c.attr(label='Inside each cross-validation training fold (imblearn Pipeline)', style='dashed',
                   fontname='Helvetica', fontsize='11')
            c.node('p1', 'Median BMI imputation (fitted on fold)')
            c.node('p2', 'Feature construction (6 fixed formulas)')
            c.node('p3', 'One-hot encoding + standardization (fitted on fold)')
            c.node('p4', 'Resampling (training data only): none | SMOTE | SMOTE-ENN | SMOTETomek')
            c.node('p5', 'Classifier: Random Forest | AdaBoost | XGBoost\n'
                         '(class weights only in the no-resampling cost-sensitive condition)')
            c.edges([('p1', 'p2'), ('p2', 'p3'), ('p3', 'p4'), ('p4', 'p5')])
        g.node('t', 'Hyperparameter tuning: GridSearchCV (stratified 5-fold, ROC-AUC)', fillcolor='#DCE9F5')
        g.node('th', 'Separate stratified 5-fold CV \u2192 out-of-fold probabilities\n'
                     '\u2192 threshold: max F1 subject to recall \u2265 0.75 (frozen)', fillcolor='#DCE9F5')
        g.node('sel', 'Model selection by cross-validated ROC-AUC\nrefit on the full training set')
        g.node('ev', 'Single evaluation on test set: Recall, Specificity, Precision, F1,\n'
                     'ROC-AUC, PR-AUC, Brier, confusion matrix, bootstrap 95% CI,\n'
                     'DeLong / McNemar / paired bootstrap (Holm-adjusted)', fillcolor='#E2F0D9')
        g.node('rcv', 'Stability analysis: repeated stratified 5\u00d75 CV\non all 5,109 records; '
                      'corrected resampled t-test,\nFriedman\u2013Nemenyi', fillcolor='#E2F0D9')
        g.node('sen', 'Sensitivity and robustness analyses:\nclass weights + resampling; extended grids;\n'
                      'SMOTE-NC variants', fillcolor='#E2F0D9')
        with g.subgraph() as s_:
            s_.attr(rank='same'); s_.node('rcv'); s_.node('sen')
        g.edges([('d', 's'), ('s', 'tr'), ('s', 'te'), ('tr', 'p1'), ('p5', 't'), ('t', 'th'), ('th', 'sel'),
                 ('sel', 'ev'), ('te', 'ev'), ('ev', 'rcv'), ('ev', 'sen')])
        g.render(os.path.join(FIG_DIR, 'figure1_research_flow'), cleanup=True)
        g.format = 'pdf'; g.render(os.path.join(FIG_DIR, 'figure1_research_flow'), cleanup=True)
        print('Figure 1 saved.')
    except Exception as e:
        print('Figure 1 skipped (graphviz not available):', repr(e))


# %%
# =============================================================================
# 16. Integrity checks, run log and export
# =============================================================================
checks = {
    'test_counts_50_972': (RUN_LOG['split']['test_counts'].get(1) == 50 and
                           RUN_LOG['split']['test_counts'].get(0) == 972),
    'train_4087': RUN_LOG['split']['n_train'] == 4087,
    'confusion_matrices_match_test_counts': bool(all(
        (r['TP'] + r['FN'] == int(y_test.sum())) and (r['TN'] + r['FP'] == int((y_test == 0).sum()))
        for r in tuned_rows)),
    'all_main_thresholds_met_recall_target': bool((main_tuned['Threshold status'] == 'OK').all()),
}
RUN_LOG['integrity_checks'] = checks
print('Integrity checks:', checks)
with open(os.path.join(OUT_DIR, 'run_log.json'), 'w') as f:
    json.dump(RUN_LOG, f, indent=2, default=str)

bundle_dir = os.path.join(OUT_DIR, '_bundle')
if os.path.exists(bundle_dir):
    shutil.rmtree(bundle_dir)
os.makedirs(bundle_dir)
shutil.copy(os.path.join(OUT_DIR, 'run_log.json'), bundle_dir)
shutil.copytree(TAB_DIR, os.path.join(bundle_dir, 'tables'))
shutil.copytree(FIG_DIR, os.path.join(bundle_dir, 'figures'))
zip_path = shutil.make_archive(os.path.join(OUT_DIR, 'results_bundle'), 'zip', bundle_dir)
shutil.rmtree(bundle_dir)
print('Results bundle:', zip_path)
try:
    from google.colab import files  # noqa: F401
    files.download(zip_path)
except Exception:
    pass
