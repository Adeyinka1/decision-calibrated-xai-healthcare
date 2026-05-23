# src/train_mlp.py

from sklearn.pipeline import Pipeline
from sklearn.neural_network import MLPClassifier

from data_loader import load_and_split_data
from config import MLP_CONFIG


def train_mlp_model():
    """
    Train a Multi-Layer Perceptron (MLP) classifier
    under the shared preprocessing pipeline.
    """
    X_train, X_test, y_train, y_test, preprocess, numeric_cols, categorical_cols = load_and_split_data()

    model = Pipeline([
        ("preprocess", preprocess),
        ("clf", MLPClassifier(**MLP_CONFIG)),
    ])

    model.fit(X_train, y_train)

    print("✅ MLP model trained.")

    return {
        "model": model,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "preprocess": preprocess,
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
        "model_name": "MLP",
    }


if __name__ == "__main__":
    outputs = train_mlp_model()
    print(f"Model ready: {outputs['model_name']}")
    print(f"Train shape: {outputs['X_train'].shape}")
    print(f"Test shape: {outputs['X_test'].shape}")
