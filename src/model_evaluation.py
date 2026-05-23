# src/model_evaluation.py

import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)

from config import TABLE_DIR
from train_logistic import train_logistic_model
from train_xgboost import train_xgboost_model
from train_mlp import train_mlp_model


def evaluate_model(model_name: str, outputs: dict) -> dict:
    """
    Evaluate one trained model on the full held-out test set.
    Returns a dictionary of standard classification metrics.
    """
    model = outputs["model"]
    X_test = outputs["X_test"]
    y_test = outputs["y_test"]

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

    metrics = {
        "model": model_name,
        "test_size": len(X_test),
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1_score": f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, y_prob),
        "true_negatives": tn,
        "false_positives": fp,
        "false_negatives": fn,
        "true_positives": tp,
        "positive_rate_predicted": float((y_pred == 1).mean()),
        "positive_rate_actual": float((y_test == 1).mean()),
    }

    return metrics


def main():
    print("Training and evaluating Logistic Regression...")
    logistic_outputs = train_logistic_model()
    logistic_metrics = evaluate_model("Logistic Regression", logistic_outputs)

    print("Training and evaluating XGBoost...")
    xgboost_outputs = train_xgboost_model(use_class_balance=True)
    xgboost_metrics = evaluate_model("XGBoost", xgboost_outputs)

    print("Training and evaluating MLP...")
    mlp_outputs = train_mlp_model()
    mlp_metrics = evaluate_model("MLP", mlp_outputs)

    results_df = pd.DataFrame([
        logistic_metrics,
        xgboost_metrics,
        mlp_metrics,
    ])

    results_df = results_df.sort_values(by="roc_auc", ascending=False).reset_index(drop=True)

    output_path = TABLE_DIR / "full_test_set_evaluation.csv"
    results_df.to_csv(output_path, index=False)


    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 1000)

    print("\n=== Full Test Set Evaluation ===")
    print(results_df)

    print(f"\n✅ Full test set evaluation saved to {output_path}")


if __name__ == "__main__":
    main()
