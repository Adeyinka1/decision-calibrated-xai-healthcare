# src/reliability_core.py

import numpy as np
import pandas as pd


def perturb_row(
    x_row: pd.Series,
    numeric_cols,
    noise_level: float = 0.05,
    rng: np.random.Generator | None = None,
) -> pd.Series:
    """
    Create one perturbed copy of a row by adding proportional Gaussian noise
    to numeric features only.
    """
    if rng is None:
        rng = np.random.default_rng(42)

    x_pert = x_row.copy()

    for col in numeric_cols:
        val = x_row[col]
        if pd.notnull(val) and val != 0:
            noise = rng.normal(loc=0.0, scale=noise_level)
            x_pert[col] = val + (noise * val)

    return x_pert


def generate_perturbed_rows(
    x_row: pd.Series,
    numeric_cols,
    n_samples: int = 20,
    noise_level: float = 0.05,
    random_state: int = 42,
) -> list[pd.Series]:
    """
    Generate multiple perturbed copies of a single patient row.
    """
    rng = np.random.default_rng(random_state)
    return [
        perturb_row(
            x_row=x_row,
            numeric_cols=numeric_cols,
            noise_level=noise_level,
            rng=rng,
        )
        for _ in range(n_samples)
    ]


def prediction_variance(
    model,
    x_row: pd.Series,
    numeric_cols,
    noise_level: float = 0.05,
    n_samples: int = 20,
    random_state: int = 42,
) -> tuple[float, float, np.ndarray]:
    """
    Compute mean predicted probability and variance under perturbation.
    Returns:
    - mean prediction
    - prediction variance
    - raw perturbed predictions
    """
    perturbed_rows = generate_perturbed_rows(
        x_row=x_row,
        numeric_cols=numeric_cols,
        n_samples=n_samples,
        noise_level=noise_level,
        random_state=random_state,
    )

    preds = []
    for x_pert in perturbed_rows:
        x_df = x_pert.to_frame().T
        prob = model.predict_proba(x_df)[:, 1][0]
        preds.append(prob)

    preds = np.asarray(preds, dtype=float)
    return float(preds.mean()), float(preds.var()), preds


def build_prediction_stability_table(
    model,
    X_subset: pd.DataFrame,
    numeric_cols,
    noise_level: float = 0.05,
    n_samples: int = 20,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Build the prediction-stability part of the results table.
    Explanation stability will be attached later by explainability_core.py
    """
    rows = []

    for i in range(len(X_subset)):
        x_row = X_subset.iloc[i]

        mean_pred, var_pred, _ = prediction_variance(
            model=model,
            x_row=x_row,
            numeric_cols=numeric_cols,
            noise_level=noise_level,
            n_samples=n_samples,
            random_state=random_state + i,
        )

        rows.append({
            "row_id": i,
            "mean_prediction": mean_pred,
            "prediction_variance": var_pred,
        })

    return pd.DataFrame(rows)
