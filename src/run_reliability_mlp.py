# src/run_reliability_mlp.py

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
from train_mlp import train_mlp_model
from reliability_core import generate_perturbed_rows, prediction_variance
from explainability_core import explanation_stability_mlp
from decision_core import (
    compute_decision_thresholds,
    apply_decision_rule,
    attach_prediction_correctness,
    summarise_decision_groups,
)


def run_mlp_reliability():
    outputs = train_mlp_model()

    model = outputs["model"]
    X_test = outputs["X_test"]
    y_test = outputs["y_test"]
    numeric_cols = outputs["numeric_cols"]

    subset_size = min(SUBSET_SIZE, len(X_test))
    X_subset = X_test.iloc[:subset_size].copy()
    y_subset = y_test.iloc[:subset_size].copy()

    print(f"Running MLP reliability analysis on {subset_size} samples...")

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

    y_pred = model.predict(X_subset)

    results_df = attach_prediction_correctness(
        results_df,
        y_true=y_subset.values,
        y_pred=y_pred,
    )

    group_accuracy, group_counts = summarise_decision_groups(results_df)

    print("\nThresholds:")
    print(f"Prediction variance threshold (DEFER): {thresholds['pred_var_thresh']:.6f}")
    print(f"Explanation stability threshold (CAUTION): {thresholds['exp_stability_thresh']:.6f}")

    print("\nFinal decision counts:")
    print(group_counts)

    print("\nAccuracy by decision group:")
    print(group_accuracy)

    results_path = TABLE_DIR / "mlp_reliability_results.csv"
    summary_path = TABLE_DIR / "mlp_decision_summary.csv"

    results_df.to_csv(results_path, index=False)

    summary_df = pd.DataFrame({
        "final_decision": group_accuracy.index,
        "group_accuracy": group_accuracy.values,
        "group_count": [group_counts.get(idx, 0) for idx in group_accuracy.index],
    })
    summary_df.to_csv(summary_path, index=False)

    print(f"\n✅ MLP results saved to {results_path}")
    print(f"✅ MLP summary saved to {summary_path}")

    return results_df, summary_df, thresholds


if __name__ == "__main__":
    run_mlp_reliability()