#!/usr/bin/env bash
# Builds and starts the stack, then checks the prediction service and that
# predictions are logged to Postgres. Run from the project root: make integration-test
set -euo pipefail

docker compose up -d --build --wait db prediction-service

echo "Health:"; curl -fsS localhost:9696/health; echo
echo "Predict:"
resp=$(curl -fsS -X POST localhost:9696/predict -H 'Content-Type: application/json' \
  -d '{"PULocationID": 130, "DOLocationID": 205, "trip_distance": 3.2}')
echo "$resp"
python3 -c "import json,sys; d=json.loads(sys.argv[1]); assert 1 < d['duration'] < 60, d" "$resp"

code=$(curl -s -o /dev/null -w '%{http_code}' -X POST localhost:9696/predict \
  -H 'Content-Type: application/json' -d '{"PULocationID": 1}')
[ "$code" = 422 ] || { echo "expected 422 for bad input, got $code"; exit 1; }

n=$(docker compose exec -T db psql -U postgres -d monitoring -tAc "select count(*) from predictions")
echo "Logged predictions: $n"
[ "$n" -ge 1 ]
echo "Integration test passed"
