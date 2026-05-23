# src/model_discovery_visuals.py

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from config import TABLE_DIR, FIGURE_DIR


def load_combined_results():
    """
    Load the combined model-level reliability results.
    """
    path = TABLE_DIR / "combined_model_results.csv"
    df = pd.read_csv(path)
    return df


def bin_stability_and_compute_accuracy(
    df: pd.DataFrame,
    model_name: str,
    stability_col: str = "prediction_variance",
    correct_col: str = "correct",
    n_bins: int = 10,
) -> pd.DataFrame:
    """
    Create quantile bins of prediction variance for one model and compute
    accuracy within each bin.

    Lower variance = more stable prediction.
    Higher variance = less stable prediction.
    """
    model_df = df[df["model"] == model_name].copy()

    # Rank-based qcut is safer if many repeated variance values exist
    model_df["stability_rank"] = model_df[stability_col].rank(method="first")

    model_df["stability_bin"] = pd.qcut(
        model_df["stability_rank"],
        q=n_bins,
        labels=False,
        duplicates="drop"
    )

    summary = (
        model_df.groupby("stability_bin")
        .agg(
            mean_variance=(stability_col, "mean"),
            bin_accuracy=(correct_col, "mean"),
            count=(correct_col, "size")
        )
        .reset_index()
        .sort_values("mean_variance")
    )

    return summary


def plot_stability_accuracy_curve(df: pd.DataFrame):
    """
    Plot model-specific curves showing how accuracy changes as prediction
    variance increases.
    """
    plt.figure(figsize=(9, 6))

    models = df["model"].unique()

    for model_name in models:
        summary = bin_stability_and_compute_accuracy(df, model_name=model_name, n_bins=10)

        plt.plot(
            summary["mean_variance"],
            summary["bin_accuracy"],
            marker="o",
            linewidth=2,
            label=model_name
        )

    plt.xlabel("Mean Prediction Variance (higher = less stable)")
    plt.ylabel("Accuracy")
    plt.xlim(0, 0.0015)
    plt.grid(alpha=0.3)
    plt.title("Figure 4.6: Stability–Accuracy Curves Across Model Architectures")
    plt.legend()
    plt.tight_layout()

    path = FIGURE_DIR / "stability_accuracy_curve.png"
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved: {path}")


def build_gap_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build Stability–Accuracy Gap summary:
    gap = ACCEPT accuracy - DEFER accuracy
    """
    summary = (
        df.groupby(["model", "final_decision"])
        .agg(group_accuracy=("correct", "mean"))
        .reset_index()
    )

    pivot = summary.pivot(
        index="model",
        columns="final_decision",
        values="group_accuracy"
    ).reset_index()

    # Make sure missing groups don't break plotting
    for col in ["ACCEPT", "DEFER", "ACCEPT_WITH_CAUTION"]:
        if col not in pivot.columns:
            pivot[col] = np.nan

    pivot["stability_accuracy_gap"] = pivot["ACCEPT"] - pivot["DEFER"]
    return pivot


def plot_gap_bar_chart(df: pd.DataFrame):
    """
    Plot the Stability–Accuracy Gap directly.
    """
    gap_df = build_gap_summary(df)

    # Sort models by gap (important!)
    gap_df = gap_df.sort_values("stability_accuracy_gap", ascending=False)

    plt.figure(figsize=(8, 5))

    bars = plt.bar(gap_df["model"], gap_df["stability_accuracy_gap"])

    # Add value labels on top of bars
    for i, v in enumerate(gap_df["stability_accuracy_gap"]):
        plt.text(i, v + 0.005, f"{v:.2f}", ha='center')

    plt.ylabel("ACCEPT Accuracy − DEFER Accuracy")
    plt.xlabel("Model")
    plt.title("Figure 4.3: Stability–Accuracy Gap by Model Architecture")
    plt.xticks(rotation=15)

    plt.grid(axis='y', alpha=0.3)  # optional but nice

    plt.tight_layout()

    path = FIGURE_DIR / "stability_accuracy_gap_bar.png"
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved: {path}")


def plot_accuracy_by_decision(df: pd.DataFrame):
    """
    Cleaner publication-style version of your existing decision-group accuracy plot.
    """
    summary = (
        df.groupby(["model", "final_decision"])
        .agg(group_accuracy=("correct", "mean"))
        .reset_index()
    )

    order = ["ACCEPT", "ACCEPT_WITH_CAUTION", "DEFER"]
    models = summary["model"].unique()

    x = np.arange(len(order))
    width = 0.18

    plt.figure(figsize=(10, 6))

    for i, model_name in enumerate(models):
        model_df = summary[summary["model"] == model_name].copy()
        model_df["final_decision"] = pd.Categorical(model_df["final_decision"], categories=order, ordered=True)
        model_df = model_df.sort_values("final_decision")

        y = []
        for dec in order:
            row = model_df[model_df["final_decision"] == dec]
            y.append(row["group_accuracy"].iloc[0] if len(row) > 0 else np.nan)

        plt.bar(x + i * width, y, width=width, label=model_name)

    plt.xticks(x + width * (len(models) - 1) / 2, order, rotation=0)
    plt.ylabel("Accuracy")
    plt.xlabel("Decision Group")
    plt.grid(axis='y', alpha=0.3)
    plt.title("Figure 4.2: Accuracy by Decision Group Across Models")
    plt.legend()
    plt.tight_layout()

    path = FIGURE_DIR / "accuracy_by_decision_group_clean.png"
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved: {path}")


def plot_decision_distribution(df: pd.DataFrame):
    """
    Cleaner publication-style decision distribution plot.
    """
    summary = (
        df.groupby(["model", "final_decision"])
        .size()
        .reset_index(name="count")
    )

    order = ["ACCEPT", "ACCEPT_WITH_CAUTION", "DEFER"]
    models = summary["model"].unique()

    x = np.arange(len(order))
    width = 0.18

    plt.figure(figsize=(10, 6))

    for i, model_name in enumerate(models):
        model_df = summary[summary["model"] == model_name].copy()
        model_df["final_decision"] = pd.Categorical(model_df["final_decision"], categories=order, ordered=True)
        model_df = model_df.sort_values("final_decision")

        y = []
        for dec in order:
            row = model_df[model_df["final_decision"] == dec]
            y.append(row["count"].iloc[0] if len(row) > 0 else 0)

        plt.bar(x + i * width, y, width=width, label=model_name)

    plt.xticks(x + width * (len(models) - 1) / 2, order, rotation=0)
    plt.ylabel("Count")
    plt.xlabel("Decision Group")
    plt.title("Figure 4.1: Distribution of Samples Across Decision Groups")
    plt.legend()
    plt.tight_layout()

    path = FIGURE_DIR / "decision_distribution_clean.png"
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved: {path}")


def plot_variance_distributionn(df: pd.DataFrame):
    """
    Cleaner variance histogram.
    """
    plt.figure(figsize=(9, 6))

    for model_name in df["model"].unique():
        subset = df[df["model"] == model_name]
        plt.hist(
            subset["prediction_variance"],
            bins=25,
            alpha=0.45,
            label=model_name
        )

    plt.xlabel("Prediction Variance")
    plt.ylabel("Frequency")
    plt.xscale("log")
    plt.title("Figure 4.4: Prediction Variance Distribution by Model")
    plt.legend()
    plt.tight_layout()

    path = FIGURE_DIR / "variance_distribution_clean.png"
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved: {path}")


def plot_explanation_stability(df: pd.DataFrame):
    """
    Cleaner explanation stability histogram.
    """
    plt.figure(figsize=(9, 6))

    for model_name in df["model"].unique():
        subset = df[df["model"] == model_name]
        plt.hist(
            subset["top_feature_overlap_mean"],
            bins=30,
            alpha=0.45,
            label=model_name
        )

    plt.xlabel("Top-K Feature Overlap")
    plt.ylabel("Frequency")
    plt.xscale("log")
    plt.title("Figure 4.5: Explanation Stability Distribution by Model")
    plt.legend()
    plt.tight_layout()

    path = FIGURE_DIR / "explanation_stability_distribution_clean.png"
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved: {path}")


def main():
    df = load_combined_results()

    plot_decision_distribution(df)
    plot_accuracy_by_decision(df)
    plot_variance_distributionn(df)
    plot_explanation_stability(df)

    # New discovery figures
    plot_stability_accuracy_curve(df)
    plot_gap_bar_chart(df)

    print("\n✅ Discovery figure suite generated successfully.")


if __name__ == "__main__":
    main()
