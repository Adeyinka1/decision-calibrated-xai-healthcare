# src/train_xgboost.py

from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from data_loader import load_and_split_data
from config import XGBOOST_BASE_CONFIG


def compute_scale_pos_weight(y_train):
    """
    Compute scale_pos_weight for imbalanced binary classification.
    Formula:
        negative_class_count / positive_class_count
    """
    positive_count = int((y_train == 1).sum())
    negative_count = int((y_train == 0).sum())

    if positive_count == 0:
        return 1.0

    return negative_count / positive_count


def train_xgboost_model(use_class_balance=True):
    """
    Train XGBoost model with shared preprocessing.
    Optionally applies scale_pos_weight for class imbalance.
    """
    X_train, X_test, y_train, y_test, preprocess, numeric_cols, categorical_cols = load_and_split_data()

    xgb_config = XGBOOST_BASE_CONFIG.copy()

    if use_class_balance:
        xgb_config["scale_pos_weight"] = compute_scale_pos_weight(y_train)
        print(f"Using scale_pos_weight = {xgb_config['scale_pos_weight']:.4f}")

    model = Pipeline([
        ("preprocess", preprocess),
        ("clf", XGBClassifier(**xgb_config)),
    ])

    model.fit(X_train, y_train)

    print("✅ XGBoost model trained.")

    return {
        "model": model,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "preprocess": preprocess,
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
        "model_name": "XGBoost",
        "xgb_config": xgb_config,
    }


if __name__ == "__main__":
    outputs = train_xgboost_model(use_class_balance=True)
    print(f"Model ready: {outputs['model_name']}")
    print(f"Train shape: {outputs['X_train'].shape}")
    print(f"Test shape: {outputs['X_test'].shape}")
