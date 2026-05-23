# src/decision_core.py

import pandas as pd


def compute_decision_thresholds(
    results_df: pd.DataFrame,
    pred_var_col: str = "prediction_variance",
    exp_stability_col: str = "top_feature_overlap_mean",
    pred_var_quantile: float = 0.75,
    exp_stability_quantile: float = 0.25,
) -> dict:
    """
    Compute quantile-based thresholds for DC-XAI decisions.

    Higher prediction variance = less stable prediction.
    Lower explanation stability = less stable explanation.
    """
    pred_var_thresh = results_df[pred_var_col].quantile(pred_var_quantile)
    exp_stability_thresh = results_df[exp_stability_col].quantile(exp_stability_quantile)

    return {
        "pred_var_thresh": float(pred_var_thresh),
        "exp_stability_thresh": float(exp_stability_thresh),
    }


def final_decision(
    pred_var: float,
    exp_stability: float,
    pred_var_thresh: float,
    exp_stability_thresh: float,
) -> str:
    """
    Decision hierarchy:
    1. Prediction instability dominates -> DEFER
    2. If prediction is stable but explanation stability is low -> ACCEPT_WITH_CAUTION
    3. If both are stable -> ACCEPT
    """
    if pred_var > pred_var_thresh:
        return "DEFER"
    elif exp_stability < exp_stability_thresh:
        return "ACCEPT_WITH_CAUTION"
    else:
        return "ACCEPT"


def apply_decision_rule(
    results_df: pd.DataFrame,
    pred_var_col: str = "prediction_variance",
    exp_stability_col: str = "top_feature_overlap_mean",
    pred_var_thresh: float | None = None,
    exp_stability_thresh: float | None = None,
) -> pd.DataFrame:
    """
    Apply DC-XAI decision labels to a reliability results dataframe.
    """
    if pred_var_thresh is None or exp_stability_thresh is None:
        thresholds = compute_decision_thresholds(
            results_df,
            pred_var_col=pred_var_col,
            exp_stability_col=exp_stability_col,
        )
        pred_var_thresh = thresholds["pred_var_thresh"]
        exp_stability_thresh = thresholds["exp_stability_thresh"]

    df = results_df.copy()
    df["final_decision"] = df.apply(
        lambda row: final_decision(
            pred_var=row[pred_var_col],
            exp_stability=row[exp_stability_col],
            pred_var_thresh=pred_var_thresh,
            exp_stability_thresh=exp_stability_thresh,
        ),
        axis=1,
    )
    return df


def attach_prediction_correctness(
    results_df: pd.DataFrame,
    y_true,
    y_pred,
) -> pd.DataFrame:
    """
    Add ground truth, prediction, and correctness fields.
    """
    df = results_df.copy()
    df["y_true"] = y_true
    df["y_pred"] = y_pred
    df["correct"] = (df["y_true"] == df["y_pred"]).astype(int)
    return df


def summarise_decision_groups(results_df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """
    Return:
    - accuracy by final decision group
    - counts by final decision group
    """
    group_accuracy = results_df.groupby("final_decision")["correct"].mean().sort_index()
    group_counts = results_df["final_decision"].value_counts().sort_index()
    return group_accuracy, group_counts
