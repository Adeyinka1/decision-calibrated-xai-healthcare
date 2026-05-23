# src/model_comparison.py

import pandas as pd
from config import TABLE_DIR


def load_model_results(filename: str, model_name: str) -> pd.DataFrame:
    """
    Load a model reliability result file and attach model label.
    """
    path = TABLE_DIR / filename
    df = pd.read_csv(path)
    df["model"] = model_name
    return df


def build_group_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Summarise decision-group behaviour for one combined dataframe.
    """
    summary = (
        df.groupby(["model", "final_decision"])
        .agg(
            group_accuracy=("correct", "mean"),
            group_count=("correct", "size"),
            mean_prediction_variance=("prediction_variance", "mean"),
            mean_explanation_stability=("top_feature_overlap_mean", "mean"),
        )
        .reset_index()
    )
    return summary


def build_model_level_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Summarise overall model-level performance and decision structure.
    """
    total_counts = df.groupby("model").size().rename("total_samples")
    accept_counts = (
        df[df["final_decision"] == "ACCEPT"]
        .groupby("model")
        .size()
        .rename("accept_count")
    )
    caution_counts = (
        df[df["final_decision"] == "ACCEPT_WITH_CAUTION"]
        .groupby("model")
        .size()
        .rename("caution_count")
    )
    defer_counts = (
        df[df["final_decision"] == "DEFER"]
        .groupby("model")
        .size()
        .rename("defer_count")
    )
    overall_accuracy = df.groupby("model")["correct"].mean().rename("overall_accuracy")
    mean_variance = df.groupby("model")["prediction_variance"].mean().rename("mean_prediction_variance")
    mean_explanation = df.groupby("model")["top_feature_overlap_mean"].mean().rename("mean_explanation_stability")

    summary = pd.concat(
        [
            total_counts,
            accept_counts,
            caution_counts,
            defer_counts,
            overall_accuracy,
            mean_variance,
            mean_explanation,
        ],
        axis=1,
    ).fillna(0)

    for col in ["accept_count", "caution_count", "defer_count"]:
        summary[col] = summary[col].astype(int)

    summary["accept_rate"] = summary["accept_count"] / summary["total_samples"]
    summary["caution_rate"] = summary["caution_count"] / summary["total_samples"]
    summary["defer_rate"] = summary["defer_count"] / summary["total_samples"]

    return summary.reset_index()


def build_pivot_accuracy(summary_df: pd.DataFrame) -> pd.DataFrame:
    """
    Create a model x decision pivot of group accuracy.
    """
    pivot = summary_df.pivot(
        index="model",
        columns="final_decision",
        values="group_accuracy"
    ).reset_index()
    return pivot


def build_pivot_counts(summary_df: pd.DataFrame) -> pd.DataFrame:
    """
    Create a model x decision pivot of group counts.
    """
    pivot = summary_df.pivot(
        index="model",
        columns="final_decision",
        values="group_count"
    ).reset_index()
    return pivot


def main():
    # -----------------------------
    # 1) Load all model outputs
    # -----------------------------
    logistic_df = load_model_results(
        "logistic_reliability_results.csv",
        "Logistic Regression"
    )
    xgboost_df = load_model_results(
        "xgboost_reliability_results.csv",
        "XGBoost"
    )
    mlp_df = load_model_results(
        "mlp_reliability_results.csv",
        "MLP"
    )
    mlp_tuned_df = load_model_results(
        "mlp_tuned_0p3_reliability_results.csv",
        "MLP (tuned)"
    )
    combined_df = pd.concat(
        [logistic_df, xgboost_df, mlp_df, mlp_tuned_df],
        ignore_index=True
    )

    # -----------------------------
    # 2) Build summaries
    # -----------------------------
    group_summary_df = build_group_summary(combined_df)
    model_summary_df = build_model_level_summary(combined_df)
    accuracy_pivot_df = build_pivot_accuracy(group_summary_df)
    counts_pivot_df = build_pivot_counts(group_summary_df)

    # -----------------------------
    # 3) Save outputs
    # -----------------------------
    combined_path = TABLE_DIR / "combined_model_results.csv"
    group_summary_path = TABLE_DIR / "model_group_summary.csv"
    model_summary_path = TABLE_DIR / "model_level_summary.csv"
    accuracy_pivot_path = TABLE_DIR / "model_accuracy_pivot.csv"
    counts_pivot_path = TABLE_DIR / "model_counts_pivot.csv"

    combined_df.to_csv(combined_path, index=False)
    group_summary_df.to_csv(group_summary_path, index=False)
    model_summary_df.to_csv(model_summary_path, index=False)
    accuracy_pivot_df.to_csv(accuracy_pivot_path, index=False)
    counts_pivot_df.to_csv(counts_pivot_path, index=False)

    # -----------------------------
    # 4) Print key outputs
    # -----------------------------
    print("\n=== Group Summary ===")
    print(group_summary_df)

    print("\n=== Model Level Summary ===")
    print(model_summary_df)

    print("\n=== Accuracy Pivot ===")
    print(accuracy_pivot_df)

    print("\n=== Counts Pivot ===")
    print(counts_pivot_df)

    print(f"\n✅ Combined results saved to {combined_path}")
    print(f"✅ Group summary saved to {group_summary_path}")
    print(f"✅ Model summary saved to {model_summary_path}")
    print(f"✅ Accuracy pivot saved to {accuracy_pivot_path}")
    print(f"✅ Counts pivot saved to {counts_pivot_path}")


if __name__ == "__main__":
    main()