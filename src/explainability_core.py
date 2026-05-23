# src/explainability_core.py

import numpy as np
import pandas as pd
import shap


def get_transformed_feature_names(preprocess, numeric_cols, categorical_cols):
    """
    Recover transformed feature names from the fitted ColumnTransformer.
    Works for:
    - numeric pipeline
    - categorical pipeline with one-hot encoding
    """
    feature_names = []

    # Numeric features
    feature_names.extend(numeric_cols)

    # Categorical one-hot features
    if len(categorical_cols) > 0:
        cat_pipeline = preprocess.named_transformers_["cat"]
        onehot = cat_pipeline.named_steps["onehot"]
        cat_feature_names = onehot.get_feature_names_out(categorical_cols).tolist()
        feature_names.extend(cat_feature_names)

    return feature_names


# ---------------------------------------------------
# Logistic Regression explanation utilities
# ---------------------------------------------------
def get_logistic_local_contributions(model, x_row: pd.Series):
    """
    Compute local contribution scores for one sample using
    transformed features and logistic regression coefficients.
    """
    x_df = x_row.to_frame().T
    preprocess = model.named_steps["preprocess"]
    clf = model.named_steps["clf"]

    X_trans = preprocess.transform(x_df)

    if hasattr(X_trans, "toarray"):
        X_trans = X_trans.toarray()

    coefs = clf.coef_[0]
    contributions = X_trans[0] * coefs
    return np.asarray(contributions, dtype=float)


# ---------------------------------------------------
# XGBoost explanation utilities
# ---------------------------------------------------
def build_xgb_tree_explainer(model, X_background: pd.DataFrame):
    """
    Build TreeSHAP explainer for the trained XGBoost model.
    The pipeline preprocess step is applied before explanation.
    """
    preprocess = model.named_steps["preprocess"]
    clf = model.named_steps["clf"]

    X_bg_trans = preprocess.transform(X_background)

    if hasattr(X_bg_trans, "toarray"):
        X_bg_trans = X_bg_trans.toarray()

    explainer = shap.TreeExplainer(clf)
    return explainer, X_bg_trans


def get_xgb_shap_contributions(model, explainer, x_row: pd.Series):
    """
    Get SHAP values for one row from the trained XGBoost pipeline.
    """
    preprocess = model.named_steps["preprocess"]
    x_df = x_row.to_frame().T
    X_trans = preprocess.transform(x_df)

    if hasattr(X_trans, "toarray"):
        X_trans = X_trans.toarray()

    shap_values = explainer.shap_values(X_trans)

    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    return np.asarray(shap_values[0], dtype=float)


# ---------------------------------------------------
# MLP explanation utilities
# ---------------------------------------------------
def _to_dense_array(X):
    """
    Convert sparse/dense transformed matrix into a dense numpy array.
    """
    if hasattr(X, "toarray"):
        return X.toarray()
    return np.asarray(X)


def _mlp_predict_proba_from_transformed(model, X_transformed: np.ndarray) -> np.ndarray:
    """
    Predict probabilities directly from transformed features by bypassing
    the pipeline wrapper and using the fitted MLP classifier.
    """
    clf = model.named_steps["clf"]
    return clf.predict_proba(X_transformed)


def get_mlp_transformed_contributions(model, x_row: pd.Series):
    """
    Compute local feature contributions for an MLP in the full transformed
    feature space by masking one transformed feature at a time and measuring
    the probability drop relative to the baseline prediction.

    This is a model-agnostic local sensitivity approximation over the actual
    input representation used by the neural network.
    """
    preprocess = model.named_steps["preprocess"]

    x_df = x_row.to_frame().T
    X_trans = preprocess.transform(x_df)
    X_trans = _to_dense_array(X_trans)

    baseline_prob = _mlp_predict_proba_from_transformed(model, X_trans)[:, 1][0]

    contributions = np.zeros(X_trans.shape[1], dtype=float)

    for j in range(X_trans.shape[1]):
        X_masked = X_trans.copy()
        X_masked[0, j] = 0.0
        masked_prob = _mlp_predict_proba_from_transformed(model, X_masked)[:, 1][0]
        contributions[j] = abs(baseline_prob - masked_prob)

    return contributions


# ---------------------------------------------------
# Generic Top-K Stability
# ---------------------------------------------------
def compute_top_k_overlap(original_contrib, perturbed_contrib, top_k=5):
    """
    Compute overlap ratio between original and perturbed top-k features.
    """
    top_original = set(np.argsort(np.abs(original_contrib))[-top_k:])
    top_perturbed = set(np.argsort(np.abs(perturbed_contrib))[-top_k:])

    overlap = len(top_original.intersection(top_perturbed)) / top_k
    return float(overlap)


def explanation_stability_logistic(
    model,
    x_row: pd.Series,
    perturbed_rows,
    top_k=5,
):
    """
    Top-k explanation stability for Logistic Regression.
    """
    original_contrib = get_logistic_local_contributions(model, x_row)

    overlaps = []
    for x_pert in perturbed_rows:
        pert_contrib = get_logistic_local_contributions(model, x_pert)
        overlap = compute_top_k_overlap(original_contrib, pert_contrib, top_k=top_k)
        overlaps.append(overlap)

    overlaps = np.asarray(overlaps, dtype=float)
    return float(overlaps.mean()), float(overlaps.std())


def explanation_stability_xgboost(
    model,
    explainer,
    x_row: pd.Series,
    perturbed_rows,
    top_k=5,
):
    """
    Top-k explanation stability for XGBoost using TreeSHAP.
    """
    original_contrib = get_xgb_shap_contributions(model, explainer, x_row)

    overlaps = []
    for x_pert in perturbed_rows:
        pert_contrib = get_xgb_shap_contributions(model, explainer, x_pert)
        overlap = compute_top_k_overlap(original_contrib, pert_contrib, top_k=top_k)
        overlaps.append(overlap)

    overlaps = np.asarray(overlaps, dtype=float)
    return float(overlaps.mean()), float(overlaps.std())


def explanation_stability_mlp(
    model,
    x_row: pd.Series,
    perturbed_rows,
    top_k=5,
):
    """
    Top-k explanation stability for MLP using transformed-feature masking
    over the full neural-network input space.
    """
    original_contrib = get_mlp_transformed_contributions(model, x_row)

    overlaps = []
    for x_pert in perturbed_rows:
        pert_contrib = get_mlp_transformed_contributions(model, x_pert)
        overlap = compute_top_k_overlap(original_contrib, pert_contrib, top_k=top_k)
        overlaps.append(overlap)

    overlaps = np.asarray(overlaps, dtype=float)
    return float(overlaps.mean()), float(overlaps.std())