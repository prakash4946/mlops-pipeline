# mlops-pipeline

Staged ML training pipeline — validate -> features -> train -> evaluate ->
register — with config/data/model hashing, quality gates, a versioned model
registry, and a GitHub Actions CI workflow. The model is a simple NumPy
logistic regression; the pipeline discipline around it is the point.

## Problem

A notebook that prints a good accuracy is not a deployable model. Teams need
to know exactly which data and config produced a model, to block models that
miss quality bars from being registered, and to reproduce a run.

## Approach

- **Config** (`config.json`, `src/config.py`): one frozen dataclass, unknown
  keys rejected, SHA-256 config hash.
- **Data (synthetic, seeded):** 2,000 samples x 8 Gaussian features, logistic
  ground truth with a quadratic term. Validation stage checks schema, NaN/Inf,
  label set, and class balance, and hashes the data.
- **Features:** standardisation using *train* statistics only (leakage-safe,
  unit-tested), plus squared terms for features 0-1.
- **Train:** NumPy logistic regression (full-batch GD, L2), model weights hashed.
- **Evaluate + quality gates:** accuracy >= 0.75, AUC >= 0.80, log-loss <= 0.60
  on the held-out split. A failing run is **not** registered and `train.py`
  exits non-zero, so CI goes red.
- **Registry** (`artifacts/registry.json`): each entry records version
  (monotonic per model name), run_id = hash(data, config), metrics, all three
  hashes, full config, and artifact path (`.npz` with weights + scaler stats).
- **CI** (`ci/github-actions-ci.yml`): GitHub Actions workflow template — copy it to
  `.github/workflows/ci.yml` to enable it; it installs deps, runs the pipeline and tests on
  push/PR. Provided for the published repo; it has not been executed on
  GitHub from this local build.

## How to run

```bash
pip install -r requirements.txt
python3 train.py        # or: python3 demo.py ; writes results.json + artifacts/
python3 -m unittest discover -s tests -v
```

Re-running `train.py` registers a new version (v2, v3, ...) with the same
run_id, since data and config are unchanged.

## Actual results (from `python3 demo.py`, see `results.json`)

- Run `bce8859c3e78f6c1`, status **registered** as `churn-logistic` **v1**
- Held-out (500 samples): **accuracy 0.776, AUC 0.8639, log-loss 0.4554**
  — all three quality gates passed
- Training loss 0.6931 -> 0.4550 over 300 epochs; positive rate 0.4525
- Data hash `44411307594ae71c`, model hash `d725205cdebc51cf`

## Limitations

- Synthetic data and a linear model: metrics say nothing about any real task.
- Registry is a JSON file (no locking, no remote storage, no promotion/
  rollback stages, no model serving integration).
- No experiment tracking beyond the registry entry, no drift monitoring, and
  the pipeline is a single process — a real system would use an orchestrator
  and artifact store.
