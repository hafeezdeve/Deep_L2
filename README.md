# Solution 1 - Originality Scoring (deps.dev + XGBoost calibration)

Gitcoin Grants Round 24, Level II. This project produces an originality score
between 0 and 1 for each of the 98 target repositories, where a higher score
means the repo relies less on its dependencies and carries more of its own weight.

## What this actually does, and why

The provided input files do not contain a usable feature matrix or trustworthy
labels. `repos_to_predict.csv` is just 98 URLs, and the originality column in the
sample file is uniform and synthetic-looking. Training a supervised model
directly on those labels would fit noise.

So instead of pretending this is a normal tabular ML problem, the model builds
the originality signal from the repositories themselves:

1. **deps.dev (primary).** For each repo, we resolve its published package and
   pull the full dependency graph (direct plus transitive) from Google's Open
   Source Insights API. This is free and needs no authentication. A repo with a
   large, deep dependency graph relative to its own code is, by definition,
   highly reliant on dependencies.
2. **GitHub API (enrichment and fallback).** We add the repo's code footprint
   (language byte totals) to measure how much first-party source it carries, and
   fall back to counting manifest dependencies when deps.dev cannot resolve a
   graph (for example, repos that publish no package).

These signals feed a transparent, auditable composite scorer. Each feature is
z-scored across the cohort so no single raw scale dominates, the weighted sum is
squashed through a logistic into (0, 1), and the result is clipped and rounded
to the submission format.

An optional XGBoost calibration head (`model.prior_blend_weight` in the config)
can blend the composite with a supervised fit on the sample labels. It is OFF by
default because those labels are not trustworthy, but the code path is fully
implemented and cross-validated for anyone who wants it.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env        # then paste your GitHub token into .env
export GITHUB_TOKEN=ghp_...  # or rely on the .env file
```

A GitHub token is optional but strongly recommended. Without it the pipeline
runs on deps.dev signals alone (still produces a valid submission) but cannot
fetch code-footprint enrichment and may hit GitHub's 60 requests/hour limit
across 98 repos. With a token the limit is 5000/hour.

## Run

```bash
make run        # full batch: features -> score -> artifacts/originality-predictions.csv
make test       # unit tests (fully offline, network is mocked)
make serve      # FastAPI service on http://localhost:8000
```

The batch pipeline writes:
- `data/processed/engineered_features.csv` - the feature matrix it built
- `artifacts/originality_model.joblib` - the fitted scorer state
- `artifacts/originality-predictions.csv` - the submission file

## API

```bash
curl -X POST http://localhost:8000/score \
  -H "Content-Type: application/json" \
  -d '{"repos": ["https://github.com/wevm/viem"]}'
```

`GET /health` reports liveness and whether a fitted model is loaded.
`GET /metrics` returns request and error counters.
Interactive docs are at `/docs`.

## Docker

```bash
docker compose run --rm pipeline   # run the batch job in a container
docker compose up api              # serve the API
```

## Project layout

```
src/
  ingestion/   deps.dev and GitHub API clients (cached, retrying)
  features/    repo -> numeric originality feature vector
  model/       composite scorer + optional XGBoost calibrator
  pipeline/    end-to-end orchestration and submission writer
  api/         FastAPI scoring service
  utils/       config loading, logging, repo URL parsing
tests/         offline unit tests
configs/       config.yaml (all tunable settings)
docker/        Dockerfile
```

## Honest limitations

- Repos with no npm/Cargo/Maven/PyPI package have no resolvable deps.dev graph.
  They lean on the GitHub manifest fallback, which is coarser. With no token in
  the sandbox these can cluster at a default score; a token spreads them out by
  code footprint.
- deps.dev resolves graphs for four ecosystems only. Solidity, Go, and Nim repos
  rely more on the GitHub fallback. This is a known gap, documented rather than
  hidden, and is exactly the kind of thing a writeup should discuss.
