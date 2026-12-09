FROM python:3.14.10-slim

WORKDIR /app

# xgboost needs the OpenMP runtime.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt

COPY taxi_duration/ taxi_duration/
COPY predict.py .
# Produced by: python -m pipelines.train_flow
COPY models/model.pkl models/model_meta.json models/

EXPOSE 9696

HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:9696/health')"

ENTRYPOINT ["gunicorn", "--bind=0.0.0.0:9696", "--workers=2", "predict:app"]
