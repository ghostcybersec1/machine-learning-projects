# Telco Customer Churn

An XGBoost churn classifier trained on IBM's Telco Customer Churn sample data. The project includes data validation, preprocessing, MLflow tracking, a FastAPI prediction endpoint, and a Gradio form.

## Run locally

Use Python 3.11 from the project directory. With Conda, create the environment once, then activate it:

```bash
conda create -n telcom-churn python=3.11
conda activate telcom-churn
python -m pip install -r requirements.txt
python scripts/download_data.py
python scripts/run_pipeline.py
python -m pytest -q
python -m uvicorn src.app.main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/docs` for the API or `http://127.0.0.1:8000/ui` for the form. The `/predict` endpoint accepts the 19 customer fields in `src/app/main.py` and returns a label and probability.

To inspect training runs:

```bash
mlflow ui --backend-store-uri ./mlruns --host 127.0.0.1 --port 5000
```

The training script writes cleaned data to `src/data/processed/`, logs metrics and artifacts to `mlruns/`, and refreshes the deployable bundle in `src/serving/model/current/`.

## Docker

The image serves the bundled model and needs no training data:

```bash
docker build -t telco-churn .
docker run --rm -p 8000:8000 telco-churn
```

## GitHub CI/CD

The project's CI/CD steps live in `.github/workflows/ci/action.yml` inside `TelcomCustomerChurn`. GitHub requires a small workflow at the `machine-learning-projects` repository root to start Actions; that workflow calls the project's action. On pushes to `main`, it runs API tests, builds and smoke tests the Docker image, then publishes it as `ghcr.io/ghostcybersec1/telco-fastapi:latest` and with the commit SHA as a tag.

```bash
docker pull ghcr.io/ghostcybersec1/telco-fastapi:latest
docker run --rm -p 8000:8000 ghcr.io/ghostcybersec1/telco-fastapi:latest
```

## Additional checks

```bash
python scripts/test_pipeline_phase1_data_features.py
python scripts/prepare_preprocessed_data.py
python scripts/test_pipeline_phase2_modeling.py --trials 30
```

The tuning script selects parameters on a validation split and reports results once on held-out test data.

## Data and reproducibility

The raw CSV comes from [IBM's public sample repository](https://github.com/IBM/telco-customer-churn-on-icp4d), which provides the [source CSV](https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv) under its [Apache 2.0 license](https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/LICENSE). `scripts/download_data.py` verifies the downloaded file's SHA-256 checksum. Raw data, processed data, notebooks, and MLflow runs are kept out of the public repository; the model bundle is included so the API can start immediately.

The checked local training run used 7,043 rows. At a 0.35 threshold, its held-out test metrics were precision 0.489, recall 0.832, F1 0.616, and ROC AUC 0.838. Metrics will vary if training parameters or data change.
