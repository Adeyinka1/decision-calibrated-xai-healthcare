# src/config.py

from pathlib import Path

# -----------------------------
# Reproducibility
# -----------------------------
RANDOM_STATE = 42

# -----------------------------
# Reliability experiment settings
# -----------------------------
SUBSET_SIZE = 1000
N_PERTURBATIONS = 20
NOISE_LEVEL = 0.05
TOP_K_FEATURES = 5

# Quantile-based thresholds for DC-XAI decisions
PRED_VAR_DEFER_QUANTILE = 0.75
EXP_STABILITY_CAUTION_QUANTILE = 0.25

# -----------------------------
# Output folders
# -----------------------------
OUTPUT_DIR = Path("outputs")
TABLE_DIR = OUTPUT_DIR / "tables"
FIGURE_DIR = OUTPUT_DIR / "figures"
MODEL_DIR = OUTPUT_DIR / "models"

for folder in [OUTPUT_DIR, TABLE_DIR, FIGURE_DIR, MODEL_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

# -----------------------------
# Model hyperparameters
# -----------------------------
LOGISTIC_CONFIG = {
    "max_iter": 2000,
    "class_weight": "balanced",
    "random_state": RANDOM_STATE,
}

XGBOOST_BASE_CONFIG = {
    "n_estimators": 200,
    "max_depth": 5,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
}

MLP_CONFIG = {
    "hidden_layer_sizes": (128, 64, 32),
    "activation": "relu",
    "solver": "adam",
    "alpha": 1e-4,
    "batch_size": 64,
    "learning_rate_init": 1e-3,
    "max_iter": 100,
    "early_stopping": True,
    "validation_fraction": 0.1,
    "random_state": RANDOM_STATE,
}
