.PHONY: install test run serve docker-build docker-pipeline clean

install:
	pip install -r requirements.txt

test:
	python -m pytest tests/ -v

run:
	python -m src.pipeline.run_pipeline

serve:
	uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload

docker-build:
	docker build -f docker/Dockerfile -t originality-xgb:latest .

docker-pipeline:
	docker compose run --rm pipeline

clean:
	rm -rf data/processed/cache artifacts/*.joblib __pycache__ .pytest_cache
	find . -name "__pycache__" -type d -exec rm -rf {} +
