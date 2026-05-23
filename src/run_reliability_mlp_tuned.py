# src/run_reliability_mlp_tuned.py

import pandas as pd
import numpy as np

from config import (
    SUBSET_SIZE,
    N_PERTURBATIONS,
    NOISE_LEVEL,
    TOP_K_FEATURES,
    RANDOM_STATE,
    TABLE_DIR,
    PRED_VAR_DEFER_QUANTILE,
    EXP_STABILITY_CAUTION_QUANTILE,
)
from train_mlp import train_mlp_model
from reliability_core import generate_perturbed_rows, prediction_variance
from explainability_core import explanation_stability_mlp
from decision_core import (
    compute_decision_thresholds,
    apply_decision_rule,
    attach_prediction_correctness,
    summarise_decision_groups,
)


TUNED_THRESHOLD = 0.30


def predict_with_custom_threshold(model, X, threshold=0.30):
    """
    Generate class predictions using a custom probability threshold
    instead of the default 0.50.
    """
    y_prob = model.predict_proba(X)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)
    return y_pred, y_prob


def prediction_variance_with_threshold(
    model,
    x_row: pd.Series,
    numeric_cols,
    threshold=0.30,
    noise_level: float = 0.05,
    n_samples: int = 20,
    random_state: int = 42,
):
    """
    Compute prediction mean/variance under perturbation and also
    track binary class flips under a custom threshold.
    """
    mean_pred, var_pred, perturbed_probs = prediction_variance(
        model=model,
        x_row=x_row,
        numeric_cols=numeric_cols,
        noise_level=noise_level,
        n_samples=n_samples,
        random_state=random_state,
    )

    perturbed_labels = (perturbed_probs >= threshold).astype(int)
    class_flip_rate = float(np.mean(perturbed_labels != perturbed_labels[0]))

    return mean_pred, var_pred, perturbed_probs, class_flip_rate


def run_mlp_reliability_tuned(threshold=TUNED_THRESHOLD):
    outputs = train_mlp_model()

    model = outputs["model"]
    X_test = outputs["X_test"]
    y_test = outputs["y_test"]
    numeric_cols = outputs["numeric_cols"]

    subset_size = min(SUBSET_SIZE, len(X_test))
    X_subset = X_test.iloc[:subset_size].copy()
    y_subset = y_test.iloc[:subset_size].copy()

    print(f"Running tuned MLP reliability analysis on {subset_size} samples...")
    print(f"Using custom classification threshold = {threshold:.2f}")

    rows = []

    for i in range(len(X_subset)):
        x_row = X_subset.iloc[i]

        perturbed_rows = generate_perturbed_rows(
            x_row=x_row,
            numeric_cols=numeric_cols,
            n_samples=N_PERTURBATIONS,
            noise_level=NOISE_LEVEL,
            random_state=RANDOM_STATE + i,
        )

        mean_pred, var_pred, _, class_flip_rate = prediction_variance_with_threshold(
            model=model,
            x_row=x_row,
            numeric_cols=numeric_cols,
            threshold=threshold,
            noise_level=NOISE_LEVEL,
            n_samples=N_PERTURBATIONS,
            random_state=RANDOM_STATE + i,
        )

        overlap_mean, overlap_std = explanation_stability_mlp(
            model=model,
            x_row=x_row,
            perturbed_rows=perturbed_rows,
            top_k=TOP_K_FEATURES,
        )

        rows.append({
            "row_id": i,
            "mean_prediction": mean_pred,
            "prediction_variance": var_pred,
            "top_feature_overlap_mean": overlap_mean,
            "top_feature_overlap_std": overlap_std,
            "class_flip_rate": class_flip_rate,
            "classification_threshold": threshold,
        })

        if (i + 1) % 100 == 0:
            print(f"Processed {i + 1}/{subset_size}")

    results_df = pd.DataFrame(rows)

    thresholds = compute_decision_thresholds(
        results_df,
        pred_var_quantile=PRED_VAR_DEFER_QUANTILE,
        exp_stability_quantile=EXP_STABILITY_CAUTION_QUANTILE,
    )

    results_df = apply_decision_rule(
        results_df,
        pred_var_thresh=thresholds["pred_var_thresh"],
        exp_stability_thresh=thresholds["exp_stability_thresh"],
    )

    # Custom-threshold predictions on the evaluation subset
    y_pred, y_prob = predict_with_custom_threshold(
        model=model,
        X=X_subset,
        threshold=threshold,
    )

    results_df = attach_prediction_correctness(
        results_df,
        y_true=y_subset.values,
        y_pred=y_pred,
    )

    results_df["predicted_probability"] = y_prob

    group_accuracy, group_counts = summarise_decision_groups(results_df)

    print("\nThresholds:")
    print(f"Prediction variance threshold (DEFER): {thresholds['pred_var_thresh']:.6f}")
    print(f"Explanation stability threshold (CAUTION): {thresholds['exp_stability_thresh']:.6f}")

    print("\nFinal decision counts:")
    print(group_counts)

    print("\nAccuracy by decision group:")
    print(group_accuracy)

    print("\nPredicted positive rate on subset:")
    print(float((y_pred == 1).mean()))

    results_path = TABLE_DIR / f"mlp_tuned_{str(threshold).replace('.', 'p')}_reliability_results.csv"
    summary_path = TABLE_DIR / f"mlp_tuned_{str(threshold).replace('.', 'p')}_decision_summary.csv"

    results_df.to_csv(results_path, index=False)

    summary_df = pd.DataFrame({
        "final_decision": group_accuracy.index,
        "group_accuracy": group_accuracy.values,
        "group_count": [group_counts.get(idx, 0) for idx in group_accuracy.index],
        "classification_threshold": threshold,
    })
    summary_df.to_csv(summary_path, index=False)

    print(f"\n✅ Tuned MLP results saved to {results_path}")
    print(f"✅ Tuned MLP summary saved to {summary_path}")

    return results_df, summary_df, thresholds


if __name__ == "__main__":
    run_mlp_reliability_tuned()
