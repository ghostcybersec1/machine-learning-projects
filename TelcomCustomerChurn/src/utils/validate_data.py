"""Fast, explicit checks for the raw Telco churn dataset."""

import pandas as pd


REQUIRED_COLUMNS = {
    "customerID", "gender", "SeniorCitizen", "Partner", "Dependents",
    "tenure", "PhoneService", "MultipleLines", "InternetService",
    "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
    "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling",
    "PaymentMethod", "MonthlyCharges", "TotalCharges", "Churn",
}


def validate_telco_data(df: pd.DataFrame) -> tuple[bool, list[str]]:
    """Return whether the raw data is usable and any concrete failures."""
    failures: list[str] = []
    if df.empty:
        failures.append("Dataset is empty")

    missing = sorted(REQUIRED_COLUMNS - set(df.columns.str.strip()))
    if missing:
        failures.append(f"Missing columns: {', '.join(missing)}")

    if "customerID" in df and df["customerID"].duplicated().any():
        failures.append("customerID contains duplicates")
    if "Churn" in df:
        values = set(df["Churn"].dropna().astype(str).str.strip())
        if df["Churn"].isna().any() or not values <= {"Yes", "No", "0", "1"}:
            failures.append("Churn must contain only Yes/No or 0/1 without missing values")

    for column in ("tenure", "MonthlyCharges", "SeniorCitizen"):
        if column in df and pd.to_numeric(df[column], errors="coerce").isna().any():
            failures.append(f"{column} contains missing or nonnumeric values")

    if "TotalCharges" in df:
        values = df["TotalCharges"].astype(str).str.strip()
        invalid = values.ne("") & pd.to_numeric(values, errors="coerce").isna()
        if invalid.any():
            failures.append("TotalCharges contains invalid nonblank values")

    return not failures, failures
