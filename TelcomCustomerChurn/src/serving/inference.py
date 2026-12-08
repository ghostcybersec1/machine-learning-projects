"""Load the trained XGBoost bundle and encode one customer consistently."""

import json
import os
from functools import lru_cache
from pathlib import Path

import pandas as pd
from xgboost import XGBClassifier

from src.data.preprocess import preprocess_data


DEFAULT_MODEL_DIR = Path(__file__).resolve().parent / "model" / "current"


@lru_cache(maxsize=1)
def _load_bundle() -> tuple[XGBClassifier, dict]:
    model_dir = Path(os.environ.get("MODEL_DIR", str(DEFAULT_MODEL_DIR)))
    metadata = json.loads((model_dir / "preprocessing.json").read_text())
    model = XGBClassifier()
    model.load_model(str(model_dir / "model.json"))
    if model.get_booster().feature_names != metadata["feature_columns"]:
        raise ValueError("Model feature names do not match preprocessing metadata")
    return model, metadata


def _encode_customer(customer: dict, metadata: dict) -> pd.DataFrame:
    missing = sorted(set(metadata["input_columns"]) - set(customer))
    if missing:
        raise ValueError(f"Missing customer fields: {', '.join(missing)}")

    row = pd.DataFrame([{column: customer[column] for column in metadata["input_columns"]}])
    row = preprocess_data(row)
    multi_columns: list[str] = []

    for column, values in metadata["categorical_values"].items():
        value = str(row.at[0, column])
        if value not in values:
            raise ValueError(f"Unknown {column} value: {value}")
        if len(values) == 2:
            if set(values) == {"No", "Yes"}:
                mapping = {"No": 0, "Yes": 1}
            elif set(values) == {"Female", "Male"}:
                mapping = {"Female": 0, "Male": 1}
            else:
                mapping = {values[0]: 0, values[1]: 1}
            row[column] = row[column].map(mapping).astype(int)
        else:
            row[column] = pd.Categorical(row[column], categories=values)
            multi_columns.append(column)

    encoded = pd.get_dummies(row, columns=multi_columns, drop_first=True, dtype=int)
    encoded = encoded.reindex(columns=metadata["feature_columns"], fill_value=0)
    return encoded.astype(float)


def predict_probability(customer: dict) -> float:
    """Return the probability that a customer will churn."""
    model, metadata = _load_bundle()
    features = _encode_customer(customer, metadata)
    return float(model.predict_proba(features)[0, 1])


def classification_threshold() -> float:
    """Return the threshold stored alongside the model."""
    return float(_load_bundle()[1]["threshold"])


def predict(customer: dict) -> str:
    """Return the churn label using the threshold saved with the model."""
    probability = predict_probability(customer)
    return "Likely to churn" if probability >= classification_threshold() else "Not likely to churn"
