FROM python:3.11-slim

LABEL org.opencontainers.image.source="https://github.com/ghostcybersec1/machine-learning-projects"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    MODEL_DIR=/app/model \
    GRADIO_ANALYTICS_ENABLED=False

WORKDIR /app

COPY requirements-serving.txt ./
RUN pip install --no-cache-dir -r requirements-serving.txt

COPY src/app/ ./src/app/
COPY src/serving/inference.py ./src/serving/
COPY src/data/load_data.py src/data/preprocess.py ./src/data/
COPY src/serving/model/current/ ./model/

EXPOSE 8000
CMD ["python", "-m", "uvicorn", "src.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
