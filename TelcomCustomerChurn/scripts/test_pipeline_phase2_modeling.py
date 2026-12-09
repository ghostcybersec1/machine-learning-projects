"""Tune XGBoost on validation data and evaluate once on held-out test data."""

import argparse
from pathlib import Path
import sys

import optuna
import pandas as pd
from sklearn.metrics import classification_report, recall_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))
from src.features.build_features import build_features


def main(trials: int = 30) -> None:
    print("=== Phase 2: Modeling with XGBoost ===")
    data_path = project_root / "src" / "data" / "processed" / "telco_churn_processed.csv"
    df = pd.read_csv(data_path)
    if df["Churn"].dtype == "object":
        df["Churn"] = df["Churn"].str.strip().map({"No": 0, "Yes": 1})
    if df["Churn"].isna().any() or not set(df["Churn"].unique()) <= {0, 1}:
        raise ValueError("Churn must contain only 0 and 1")

    df = build_features(df, target_col="Churn")
    X = df.drop(columns=["Churn"])
    y = df["Churn"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train, y_train, test_size=0.2, stratify=y_train, random_state=42
    )
    threshold = 0.4

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 300, 800),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "gamma": trial.suggest_float("gamma", 0, 5),
            "reg_alpha": trial.suggest_float("reg_alpha", 0, 5),
            "reg_lambda": trial.suggest_float("reg_lambda", 0, 5),
            "random_state": 42,
            "n_jobs": -1,
            "scale_pos_weight": (y_fit == 0).sum() / (y_fit == 1).sum(),
            "eval_metric": "logloss",
        }
        model = XGBClassifier(**params)
        model.fit(X_fit, y_fit)
        predicted = (model.predict_proba(X_val)[:, 1] >= threshold).astype(int)
        return recall_score(y_val, predicted)

    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=42)
    )
    study.optimize(objective, n_trials=trials)
    best_params = {
        **study.best_params,
        "random_state": 42,
        "n_jobs": -1,
        "scale_pos_weight": (y_train == 0).sum() / (y_train == 1).sum(),
        "eval_metric": "logloss",
    }
    model = XGBClassifier(**best_params)
    model.fit(X_train, y_train)
    test_predictions = (model.predict_proba(X_test)[:, 1] >= threshold).astype(int)
    print("Best parameters:", study.best_params)
    print(f"Validation recall: {study.best_value:.3f}")
    print("Held-out test results:\n", classification_report(y_test, test_predictions, digits=3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=30)
    main(parser.parse_args().trials)
