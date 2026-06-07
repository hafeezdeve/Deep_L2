FROM python:3.12-slim

WORKDIR /app

# System deps for xgboost (libgomp) and clean apt cache.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY configs/ ./configs/
COPY data/raw/ ./data/raw/

# GITHUB_TOKEN is injected at runtime, never baked into the image.
ENV PYTHONUNBUFFERED=1

EXPOSE 8000

# Default: serve the scoring API. Override CMD to run the batch pipeline.
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
