# src/data_loader.py

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline


def load_and_split_data():
    # 1) Load modelling dataset
    df = pd.read_parquet("outputs/tables/model_table.parquet")

    # 2) Basic data cleanup
    id_cols = ["subject_id", "hadm_id", "stay_id"]
    df = df.drop(columns=[c for c in id_cols if c in df.columns], errors="ignore")

    # Separate label
    y = df["label_mortality"].astype(int)
    X = df.drop(columns=["label_mortality"])

    # 3) Handle datetime columns
    datetime_cols = X.select_dtypes(
        include=["datetime64[ns]", "datetime64[ns, UTC]"]
    ).columns.tolist()

    if len(datetime_cols) > 0:
        print("Dropping datetime columns:", datetime_cols)
        X = X.drop(columns=datetime_cols)

    # 4) Split columns by type
    numeric_cols = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]

    print(
        f"Numeric cols: {len(numeric_cols)} | "
        f"Categorical cols: {len(categorical_cols)} | "
        f"Total: {X.shape[1]}"
    )

    # 5) Preprocessing
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocess = ColumnTransformer([
        ("num", numeric_pipe, numeric_cols),
        ("cat", categorical_pipe, categorical_cols),
    ])

    # 6) Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    return X_train, X_test, y_train, y_test, preprocess, numeric_cols, categorical_cols