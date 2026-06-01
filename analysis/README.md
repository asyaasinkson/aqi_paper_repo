# Analysis scripts

All scripts are flat in this folder and locate the repo root via
`ROOT = Path(__file__).resolve().parents[1]`, then read
`ROOT/data/wmt25-all-segments-unified.csv`. Run from anywhere:

```bash
python analysis/<script>.py
```

Outputs (models, formula JSON, figures, eval CSVs) are written under
`artifacts/` (and figures consumed by the paper land in `paper/figures/`).

## Run order

### 1. Data preparation
| Script | Purpose |
|---|---|
| `merge_and_filter.py` | Merge per-system scores, keep target language pairs |
| `filter_strict.py` | Strict filtering of segments |
| `split_dataset.py` | Train / test splits |
| `dataset_composition_report.py` | Dataset composition stats (paper §2.1, Table 2) |

### 2. Metric audit & normalisation
| Script | Purpose |
|---|---|
| `aqi_v2_calibration.py` | Inter-annotator agreement (r = 0.425), six-metric audit, LP offsets (§2.2–2.3) |
| `aqi_mx_normalization.py` | MetricX-XXL linear vs exponential normalisation (§2.4) |

### 3. Formula development
| Script | Purpose |
|---|---|
| `aqi_closed_form_report.py` | All closed-form composites: F7-linear/exp, Geo3/4/5 (§3.4) |
| `aqi_formula_trainer.py` | Unified closed-form trainer: Ridge + per-LP offsets |
| `refit_and_compare.py` | Refit F7 weights (linear vs exp), all finalist metrics (§3.6) |
| `extract_model_formulas.py` | Dump fitted coefficients to JSON |

### 4. ML baselines (the auto-only ceiling)
| Script | Purpose |
|---|---|
| `aqi_models_train.py` | Train sklearn/LightGBM/XGBoost models (GradientBoosting, RandomForest, KNN, MLP, …) |
| `aqi_model_formulas_report.py` | Evaluate the trained model zoo (§3.4.4, Table 8) |

### 5. Neural experiments (§3.8 — disqualified for label leakage)
| Script | Purpose |
|---|---|
| `aqi_neural_precompute_v3.py` | Precompute MiniLM embeddings (regenerates `artifacts/neural_v3/embeddings.npz`) |
| `aqi_neural_train_v3.py` | Train neural head; `USE_ERROR_FEATS=1` is the leakage variant |
| `aqi_neural_models_report.py` | Compare neural v1/v2/v3 on the test set |

### 6. Human-in-the-loop
| Script | Purpose |
|---|---|
| `aqi_hitl_alpha.py` | α sweep against an independent annotator; final α = 0.30 (§4) |

### 7. Final evaluation & figures
| Script | Purpose |
|---|---|
| `aqi_test_evaluation.py` | Held-out test evaluation (uses `data/test_batch_600_fresh/`) |
| `aqi_final_comparison.py` | Master comparison of all variants (§3.5, Table 9) |
| `aqi_overall_winner_report.py` | Top-1 / top-5 selection |
| `aqi_experiments_report.py` | Additional experiment ablations |
| `make_f7_scatter.py` | F7-linear vs human scatter (Figure 5) |
| `scatter_candidates.py` | Candidate-formula scatter plots (Figure 3.5 panels) |
