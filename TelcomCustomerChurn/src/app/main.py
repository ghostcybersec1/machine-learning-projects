"""FastAPI and Gradio entry points for the Telco churn model."""

from fastapi import FastAPI, HTTPException
import gradio as gr
from pydantic import BaseModel, Field

from src.serving.inference import classification_threshold, predict_probability


class CustomerData(BaseModel):
    gender: str
    SeniorCitizen: int = Field(ge=0, le=1)
    Partner: str
    Dependents: str
    tenure: int = Field(ge=0)
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float = Field(ge=0)


app = FastAPI(title="Telco Customer Churn Prediction API", version="1.0.0")


@app.get("/")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict")
def predict_customer(customer: CustomerData) -> dict[str, str | float]:
    try:
        probability = predict_probability(customer.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    label = "Likely to churn" if probability >= classification_threshold() else "Not likely to churn"
    return {"prediction": label, "probability": round(probability, 4)}


def gradio_predict(
    gender, senior_citizen, partner, dependents, tenure, phone_service,
    multiple_lines, internet_service, online_security, online_backup,
    device_protection, tech_support, streaming_tv, streaming_movies,
    contract, paperless_billing, payment_method, monthly_charges, total_charges,
):
    customer = CustomerData(
        gender=gender, SeniorCitizen=int(senior_citizen), Partner=partner,
        Dependents=dependents, tenure=int(tenure), PhoneService=phone_service,
        MultipleLines=multiple_lines, InternetService=internet_service,
        OnlineSecurity=online_security, OnlineBackup=online_backup,
        DeviceProtection=device_protection, TechSupport=tech_support,
        StreamingTV=streaming_tv, StreamingMovies=streaming_movies,
        Contract=contract, PaperlessBilling=paperless_billing,
        PaymentMethod=payment_method, MonthlyCharges=float(monthly_charges),
        TotalCharges=float(total_charges),
    )
    result = predict_customer(customer)
    return f"{result['prediction']} ({result['probability']:.1%} probability)"


yes_no = ["No", "Yes"]
internet_options = ["No", "Yes", "No internet service"]
demo = gr.Interface(
    fn=gradio_predict,
    inputs=[
        gr.Dropdown(["Female", "Male"], value="Female", label="Gender"),
        gr.Dropdown([0, 1], value=0, label="Senior Citizen"),
        gr.Dropdown(yes_no, value="No", label="Partner"),
        gr.Dropdown(yes_no, value="No", label="Dependents"),
        gr.Number(value=1, label="Tenure (months)"),
        gr.Dropdown(yes_no, value="Yes", label="Phone Service"),
        gr.Dropdown(["No", "Yes", "No phone service"], value="No", label="Multiple Lines"),
        gr.Dropdown(["DSL", "Fiber optic", "No"], value="DSL", label="Internet Service"),
        gr.Dropdown(internet_options, value="No", label="Online Security"),
        gr.Dropdown(internet_options, value="No", label="Online Backup"),
        gr.Dropdown(internet_options, value="No", label="Device Protection"),
        gr.Dropdown(internet_options, value="No", label="Tech Support"),
        gr.Dropdown(internet_options, value="No", label="Streaming TV"),
        gr.Dropdown(internet_options, value="No", label="Streaming Movies"),
        gr.Dropdown(["Month-to-month", "One year", "Two year"], value="Month-to-month", label="Contract"),
        gr.Dropdown(yes_no, value="No", label="Paperless Billing"),
        gr.Dropdown(
            ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
            value="Electronic check", label="Payment Method",
        ),
        gr.Number(value=70.0, label="Monthly Charges"),
        gr.Number(value=70.0, label="Total Charges"),
    ],
    outputs=gr.Textbox(label="Churn Prediction"),
    title="Telco Customer Churn Predictor",
)
app = gr.mount_gradio_app(app, demo, path="/ui")
