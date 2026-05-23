# src/run_reliability_logistic.py

import pandas as pd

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
from train_logistic import train_logistic_model
from reliability_core import generate_perturbed_rows, prediction_variance
from explainability_core import explanation_stability_logistic
from decision_core import (
    compute_decision_thresholds,
    apply_decision_rule,
    attach_prediction_correctness,
    summarise_decision_groups,
)


def run_logistic_reliability():
    # -----------------------------
    # 1) Train / load model outputs
    # -----------------------------
    outputs = train_logistic_model()

    model = outputs["model"]
    X_test = outputs["X_test"]
    y_test = outputs["y_test"]
    numeric_cols = outputs["numeric_cols"]

    # -----------------------------
    # 2) Representative subset
    # -----------------------------
    subset_size = min(SUBSET_SIZE, len(X_test))
    X_subset = X_test.iloc[:subset_size].copy()
    y_subset = y_test.iloc[:subset_size].copy()

    print(f"Running Logistic reliability analysis on {subset_size} test samples...")

    # -----------------------------
    # 3) Reliability analysis
    # -----------------------------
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

        mean_pred, var_pred, _ = prediction_variance(
            model=model,
            x_row=x_row,
            numeric_cols=numeric_cols,
            noise_level=NOISE_LEVEL,
            n_samples=N_PERTURBATIONS,
            random_state=RANDOM_STATE + i,
        )

        overlap_mean, overlap_std = explanation_stability_logistic(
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
        })

        if (i + 1) % 100 == 0:
            print(f"Processed {i + 1}/{subset_size} samples")

    results_df = pd.DataFrame(rows)

    # -----------------------------
    # 4) Apply DC-XAI decision rule
    # -----------------------------
    thresholds = compute_decision_thresholds(
        results_df,
        pred_var_col="prediction_variance",
        exp_stability_col="top_feature_overlap_mean",
        pred_var_quantile=PRED_VAR_DEFER_QUANTILE,
        exp_stability_quantile=EXP_STABILITY_CAUTION_QUANTILE,
    )

    results_df = apply_decision_rule(
        results_df,
        pred_var_col="prediction_variance",
        exp_stability_col="top_feature_overlap_mean",
        pred_var_thresh=thresholds["pred_var_thresh"],
        exp_stability_thresh=thresholds["exp_stability_thresh"],
    )

    # -----------------------------
    # 5) Attach predictions + correctness
    # -----------------------------
    y_pred = model.predict(X_subset)

    results_df = attach_prediction_correctness(
        results_df=results_df,
        y_true=y_subset.values,
        y_pred=y_pred,
    )

    # -----------------------------
    # 6) Summaries
    # -----------------------------
    group_accuracy, group_counts = summarise_decision_groups(results_df)

    print("\nThresholds:")
    print(f"Prediction variance threshold (DEFER): {thresholds['pred_var_thresh']:.6f}")
    print(f"Explanation stability threshold (CAUTION): {thresholds['exp_stability_thresh']:.6f}")

    print("\nFinal decision counts:")
    print(group_counts)

    print("\nAccuracy by decision group:")
    print(group_accuracy)

    # -----------------------------
    # 7) Save outputs
    # -----------------------------
    results_path = TABLE_DIR / "logistic_reliability_results.csv"
    summary_path = TABLE_DIR / "logistic_decision_summary.csv"

    results_df.to_csv(results_path, index=False)

    summary_df = pd.DataFrame({
        "final_decision": group_accuracy.index,
        "group_accuracy": group_accuracy.values,
        "group_count": [group_counts.get(idx, 0) for idx in group_accuracy.index],
    })
    summary_df.to_csv(summary_path, index=False)

    print(f"\n✅ Logistic reliability results saved to {results_path}")
    print(f"✅ Logistic summary saved to {summary_path}")

    return results_df, summary_df, thresholds


if __name__ == "__main__":
    run_logistic_reliability()
