# Prediction service. Dependencies come from uv.lock, so the image has exactly
# the library versions the model was trained with.
FROM python:3.14-slim

COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /usr/local/bin/uv

# xgboost needs the OpenMP runtime.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PATH="/app/.venv/bin:$PATH"

# Only the serving dependencies (no pipeline/dev/notebook groups). This layer
# is cached until pyproject.toml or uv.lock changes.
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --locked --no-default-groups --no-cache

COPY taxi_duration/ taxi_duration/
COPY predict.py .
# Produced by: make train
COPY models/model.pkl models/model_meta.json models/

RUN useradd --system --uid 10001 app
USER app

EXPOSE 9696

HEALTHCHECK --interval=30s --timeout=3s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:9696/health')"

# One process per container: Prometheus metrics live in the process, so several
# workers would each report partial counts. Scale with more containers instead
# (docker compose up --scale prediction-service=N, or Kubernetes replicas).
CMD ["uvicorn", "predict:app", "--host", "0.0.0.0", "--port", "9696"]
