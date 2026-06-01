# Alconost Quality Index (AQI)

Code, models, and paper source for **"Alconost Quality Index (AQI): a composite
human-calibrated metric for machine translation quality assessment"**
(Anastasia Serdiukova, Alconost Research).

AQI is a composite, human-calibrated index of MT quality that combines a small
set of automatic metrics into a single interpretable scalar on a `[0, 100]`
scale, calibrated against human holistic scores from the WMT25 General-MT
corpus.

## The final formula

The recommended auto-only index (`F7`, three positive weights, no free
parameters except the MetricX-XXL normalisation constant):

```
AQI_linear = 0.40 · (1 − MetricX-XXL / 25) · 100      # clipped to [0,100]
           + 0.30 · xCOMET-XXL · 100
           + 0.30 · BERTScore-F1 · 100
```

Exponential MetricX-XXL normalisation variant:

```
AQI_exp = 0.40 · e^(−MetricX-XXL / 3) · 100
        + 0.30 · xCOMET-XXL · 100
        + 0.30 · BERTScore-F1 · 100
```

Optional human-in-the-loop blend (final α = 0.30):

```
AQI_H = 0.70 · AQI_F7 + 0.30 · human
```

Tier boundaries: **Good ≥ 85**, **Medium 60–85**, **Bad < 60**.

Headline result: F7-linear reaches Pearson ρ ≈ 0.483, tier-agreement 46.5 %,
MAE 14.55 on 5-fold CV; the human-in-the-loop blend lifts ρ to ≈ 0.53. The
inter-annotator ceiling on the same corpus is r = 0.425.

## Repository layout

```
data/        Canonical AQI corpus + held-out test set (see data/README.md for raw data)
analysis/    All experiment scripts (flat). Run order in analysis/README.md
aqi_artifacts/ Trained models, formula coefficients (JSON), test-eval results, figures
paper/       LaTeX source of the paper (compile to PDF — see below)
docs/        Methodology, formula catalog, per-LP calibration, briefing
humeval/     Human-evaluation pipeline that produced the human scores (data origin)
```

## Reproducibility pipeline

```
data/wmt25-all-segments-unified.csv         (canonical corpus, n = 3450 unique segments)
        │
        ▼  python analysis/<script>.py      (scripts read ROOT/data/wmt25-all-segments-unified.csv)
        ▼
aqi_artifacts/  (formulas/*.json, models/*.pkl, neural/*.pt, test_eval_*)
        │
        ▼  figure scripts (savefig)
        ▼
paper/figures/*.png  →  paper/main.tex + sections/  →  PDF
```

See `analysis/README.md` for the exact run order.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install pandas numpy scipy scikit-learn lightgbm xgboost matplotlib
# Neural experiments (optional, §3.8) also need:
pip install torch sentence-transformers
```

## Build the paper

```bash
cd paper && latexmk -pdf main.tex      # or upload the paper/ folder to Overleaf
```

## Notes

- Raw WMT25 system outputs and full human-eval are **not** stored here — they
  are the public WMT25 release. `data/README.md` documents how to fetch them.
- The two large RandomForest `.pkl` models are not shipped; retrain them in
  seconds via `analysis/aqi_models_train.py`.
- Neural text-encoder models (`aqi_artifacts/neural*`) are the experiments from
  §3.8, **disqualified for label leakage** — kept for documentation. Their
  `embeddings.npz` caches are regenerable via `aqi_neural_precompute_v3.py`.
