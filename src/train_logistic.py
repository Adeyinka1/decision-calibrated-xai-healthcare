# src/train_logistic.py

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

from data_loader import load_and_split_data
from config import LOGISTIC_CONFIG


def train_logistic_model():
    """
    Train the baseline Logistic Regression model
    under the shared preprocessing pipeline.
    """
    X_train, X_test, y_train, y_test, preprocess, numeric_cols, categorical_cols = load_and_split_data()

    model = Pipeline([
        ("preprocess", preprocess),
        ("clf", LogisticRegression(**LOGISTIC_CONFIG)),
    ])

    model.fit(X_train, y_train)

    print("✅ Logistic Regression model trained.")

    return {
        "model": model,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "preprocess": preprocess,
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
        "model_name": "Logistic Regression",
    }


if __name__ == "__main__":
    outputs = train_logistic_model()
    print(f"Model ready: {outputs['model_name']}")
    print(f"Train shape: {outputs['X_train'].shape}")
    print(f"Test shape: {outputs['X_test'].shape}")
