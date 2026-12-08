"""API checks that run without starting a separate web server."""

from fastapi.testclient import TestClient

from src.app.main import app


SAMPLE_CUSTOMER = {
    "gender": "Male", "SeniorCitizen": 0, "Partner": "Yes",
    "Dependents": "No", "tenure": 5, "PhoneService": "Yes",
    "MultipleLines": "No", "InternetService": "Fiber optic",
    "OnlineSecurity": "No", "OnlineBackup": "Yes",
    "DeviceProtection": "No", "TechSupport": "No",
    "StreamingTV": "Yes", "StreamingMovies": "Yes",
    "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check", "MonthlyCharges": 70.35,
    "TotalCharges": 350.75,
}


def test_health_and_prediction():
    with TestClient(app) as client:
        assert client.get("/").json() == {"status": "ok"}
        response = client.post("/predict", json=SAMPLE_CUSTOMER)
    assert response.status_code == 200
    result = response.json()
    assert result["prediction"] in {"Likely to churn", "Not likely to churn"}
    assert 0 <= result["probability"] <= 1


def test_unknown_category_is_rejected():
    invalid = {**SAMPLE_CUSTOMER, "InternetService": "Satellite"}
    with TestClient(app) as client:
        response = client.post("/predict", json=invalid)
    assert response.status_code == 422
