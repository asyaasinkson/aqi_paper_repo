# AQI: metrics-only models & formulas (no src/tgt text)

Companion to [MODELS_FULL_DATA.md](MODELS_FULL_DATA.md). This doc covers everything that consumes **only the 6 precomputed metric scores** (`bert_xxl_f1`, `chrf`, `cometkiwi_xxl`, `metricx_hybrid_xxl`, `ter`, `xcomet`) — closed-form legacy formulas, F1–F8 weighted formulas, linear-regression formulas (ridge / lasso / elasticnet), per-LP variants, and the sklearn M1–M7 ML zoo across 4 prediction tasks.

Neural models (v1/v2/v3 with src+tgt+ref embeddings) live in `MODELS_FULL_DATA.md` and are **not** repeated here.

## Test split (shared with MODELS_FULL_DATA)

- File: `batch_1000segs_merged.csv`
- n = 900 segments (stratified 15% holdout, seed 42)
- LP breakdown: cs→de_DE 200, en→cs_CZ 200, en→et_EE 200, en→ru_RU 300
- Human score: mean 73.76, std 18.87
- has_major: 28.9 %

Train: full 3,450 segments from `data/wmt25-all-segments-unified.csv` (B2/B variants augmented with synth → 6,132).

LP offsets (added to residual prediction):
`cs->de_DE: +12.08`, `en->cs_CZ: +10.78`, `en->et_EE: -3.94`, `en->ru_RU: +4.57`.

## Source artifacts

| File | What |
|---|---|
| [aqi_artifacts/test_eval_formulas.csv](aqi_artifacts/test_eval_formulas.csv) | 16 formulas × test metrics |
| [aqi_artifacts/test_eval_correlations.csv](aqi_artifacts/test_eval_correlations.csv) | rho/pearson vs score, mqm, num_major — formulas + ML models |
| [aqi_artifacts/test_eval_models.csv](aqi_artifacts/test_eval_models.csv) | M1–M7 × {A,B1,B2,B3} test eval |
| [aqi_artifacts/model_leaderboard.csv](aqi_artifacts/model_leaderboard.csv) | 5-fold CV M1–M7 leaderboard |
| [aqi_artifacts/aqi_ml_results.json](aqi_artifacts/aqi_ml_results.json) | step1 LinReg + RF importances + thresholds |
| [aqi_artifacts/formulas/](aqi_artifacts/formulas/) | 15 linear-formula JSONs |
| [aqi_artifacts/formulas_per_lp/](aqi_artifacts/formulas_per_lp/) | 12 per-LP track-A formulas |
| [analysis/aqi_v2_calibration.json](analysis/aqi_v2_calibration.json) | F-formula weights + thresholds + LP offsets |
| [analysis/aqi_test_evaluation.py](analysis/aqi_test_evaluation.py) (lines 289–330) | closed-form formula source |

---

## 1. Master leaderboard (test set, sorted by Spearman ρ vs human `score`)

From `test_eval_correlations.csv` (n=900). Pearson alongside Spearman; full 43 entries.

| # | predictor | ρ vs score | pearson vs score | ρ vs mqm | ρ vs n_major |
|---|---|---|---|---|---|
| 1 | F1 AQI-Core (uses MQM) | 0.668 | 0.627 | -0.743 | -0.661 |
| 2 | F1 AQI-Core + LP (uses MQM) | 0.667 | 0.668 | -0.613 | -0.508 |
| 3 | F5 AQI-TierAgree-v2 (uses MQM) | 0.623 | 0.607 | -0.604 | -0.522 |
| 4 | AQI-Comp (legacy v2 5m, uses MQM) | 0.608 | 0.600 | -0.478 | -0.406 |
| 5 | AQI-MQM (legacy, uses MQM) | 0.587 | 0.563 | -0.626 | -0.568 |
| 6 | AQI-Harmonic (legacy, uses MQM) | 0.570 | 0.565 | -0.434 | -0.363 |
| 7 | F6 AQI-Harmonic-v2 (uses MQM) | 0.568 | 0.559 | -0.429 | -0.352 |
| 8 | AQI-Neural (legacy, no-MQM) | 0.541 | 0.536 | -0.409 | -0.338 |
| 9 | A_score_reg__M6_MLP | 0.539 | 0.547 | -0.367 | -0.282 |
| 10 | B2_has_major_clf__M1_LogReg | 0.536 | 0.562 | -0.389 | -0.311 |
| 11 | AQI-Auto (legacy, no-MQM) | 0.534 | 0.523 | -0.390 | -0.326 |
| 12 | F7 AQI-NoMQM-Pro (no-MQM) | 0.531 | 0.488 | -0.379 | -0.303 |
| 13 | F4 AQI-MajorError (no-MQM) | 0.531 | 0.488 | -0.379 | -0.303 |
| 14 | AQI-Auto-v2 (legacy, no-MQM) | 0.530 | 0.525 | -0.395 | -0.335 |
| 15 | A_score_reg__M1_Ridge | 0.522 | 0.532 | -0.328 | -0.250 |
| 16 | B1_mqm_penalty_reg__M1_Ridge | 0.519 | 0.545 | -0.399 | -0.311 |
| 17 | A_score_reg__M7_KNN | 0.517 | 0.531 | -0.350 | -0.267 |
| 18 | F3 AQI-Ref-NoMQM (no-MQM) | 0.515 | 0.479 | -0.367 | -0.298 |
| 19 | A_score_reg__M2_RandomForest | 0.515 | 0.527 | -0.357 | -0.277 |
| 20 | A_score_reg__M5_XGBoost | 0.515 | 0.530 | -0.366 | -0.273 |
| 21 | A_score_reg__M4_LightGBM | 0.507 | 0.525 | -0.357 | -0.271 |
| 22 | B1_mqm_penalty_reg__M6_MLP | 0.503 | 0.511 | -0.407 | -0.320 |
| 23 | A_score_reg__M3_HistGB | 0.494 | 0.517 | -0.344 | -0.257 |
| 24 | B1_mqm_penalty_reg__M7_KNN | 0.484 | 0.481 | -0.372 | -0.299 |
| 25 | B3_severity_3cls__M1_LogReg | 0.464 | 0.463 | -0.326 | -0.253 |
| 26 | AQI-Robust (legacy, no-MQM) | 0.463 | 0.424 | -0.320 | -0.274 |
| 27 | B2_has_major_clf__M7_KNN | 0.462 | 0.480 | -0.367 | -0.307 |
| 28 | F2 AQI-RefFree-v2 (no-MQM, no-ref) | 0.448 | 0.424 | -0.375 | -0.332 |
| 29 | F8 AQI-RefFree-Pro (no-MQM, no-ref) | 0.448 | 0.422 | -0.374 | -0.333 |
| 30 | B1_mqm_penalty_reg__M2_RandomForest | 0.438 | 0.428 | -0.334 | -0.266 |
| 31 | B2_has_major_clf__M6_MLP | 0.434 | 0.417 | -0.388 | -0.329 |
| 32 | B1_mqm_penalty_reg__M5_XGBoost | 0.415 | 0.408 | -0.338 | -0.256 |
| 33 | B3_severity_3cls__M6_MLP | 0.385 | 0.372 | -0.355 | -0.308 |
| 34 | B2_has_major_clf__M2_RandomForest | 0.381 | 0.392 | -0.295 | -0.255 |
| 35 | B1_mqm_penalty_reg__M4_LightGBM | 0.378 | 0.350 | -0.316 | -0.241 |
| 36 | B2_has_major_clf__M4_LightGBM | 0.362 | 0.368 | -0.309 | -0.259 |
| 37 | B2_has_major_clf__M5_XGBoost | 0.360 | 0.387 | -0.309 | -0.264 |
| 38 | B3_severity_3cls__M7_KNN | 0.356 | 0.351 | -0.279 | -0.227 |
| 39 | B1_mqm_penalty_reg__M3_HistGB | 0.355 | 0.359 | -0.298 | -0.236 |
| 40 | B3_severity_3cls__M2_RandomForest | 0.352 | 0.333 | -0.317 | -0.271 |
| 41 | B3_severity_3cls__M4_LightGBM | 0.332 | 0.320 | -0.331 | -0.263 |
| 42 | B3_severity_3cls__M5_XGBoost | 0.322 | 0.313 | -0.272 | -0.220 |
| 43 | B2_has_major_clf__M3_HistGB | 0.300 | 0.313 | -0.271 | -0.232 |
| 44 | B3_severity_3cls__M3_HistGB | 0.262 | 0.237 | -0.222 | -0.150 |

---

## 2. Legacy closed-form formulas (no fitting)

Source: `analysis/aqi_test_evaluation.py:289–297`. Test metrics from `test_eval_formulas.csv`.

`*_n` = min-max normalized to [0,1] across the eval set. `mqm_n` derived from MQM penalty (lower penalty → higher score). Tier thresholds 85 / 60 (good/bad) for all 7.

| Formula | Expression | uses MQM | mean | ρ | MAE | RMSE | TierAgree % |
|---|---|---|---|---|---|---|---|
| AQI-Auto | `sqrt(ck_n * mx_n) * 100` | no | 43.24 | 0.534 | 31.53 | 35.40 | 31.44 |
| AQI-Neural | `(ck_n * mx_n * xc_n)^(1/3) * 100` | no | 49.94 | 0.541 | 25.63 | 29.54 | 33.56 |
| AQI-Robust | `median([ck_n, mx_n, xc_n, bert_n, chrf_n, ter_n]) * 100` | no | 59.88 | 0.463 | 19.06 | 22.44 | 39.44 |
| AQI-Auto-v2 | `(ck_n^0.6 * mx_n^0.4) * 100` | no | 47.94 | 0.530 | 27.27 | 31.22 | 33.00 |
| AQI-MQM | `ck100 * 0.35 + mx100 * 0.25 + mqm100 * 0.40` | **yes** | 68.71 | 0.587 | 13.60 | 16.40 | 48.00 |
| AQI-Comp | `(chrf_n * bert_n * xc_n * mx_n * mqm_n)^(1/5) * 100` | **yes** | 55.64 | 0.608 | 20.52 | 23.69 | 37.00 |
| AQI-Harmonic | `3 / (1/ck_n + 1/mx_n + 1/mqm_n) * 100` | **yes** | 44.16 | 0.570 | 30.77 | 34.99 | 33.22 |

---

## 3. F1–F8 weighted formulas

Source: `aqi_test_evaluation.py:299–330` + weights/thresholds from `aqi_v2_calibration.json`.
Where `*100` operands are pre-scaled metric values (e.g. `mx100 = (1 - mx_n) * 100` style — see calibration).

### F1 AQI-Core (uses MQM) — recommended
- `mx100 * 0.30 + xc100 * 0.05 + mqm100 * 0.65` (note: calibration JSON shows weights `[0.3, 0.0, 0.7]`; impl uses `[0.30, 0.05, 0.65]`)
- Thresholds 70 / 55. Use case: Final QA gate with human review.
- Test: ρ=0.668, MAE=12.32, RMSE=15.10, TierAgree 53.56 %, mean 70.29.

### F1 AQI-Core + LP offset (uses MQM)
- F1 + LP offset table above.
- Test: ρ=0.667, MAE=11.24, RMSE=14.38, TierAgree 51.56 %, mean 76.02.

### F2 AQI-RefFree-v2 (no MQM, no ref)
- `mx100 * 0.70 + ck100 * 0.30`
- Thresholds 55 / 30. Use case: Pre-screening batches before human review.
- Test: ρ=0.448, MAE=21.93, RMSE=26.31, TierAgree 47.11 %, mean 54.99.

### F3 AQI-Ref-NoMQM (no MQM)
- `xc100 * 0.60 + mx100 * 0.30 + chrf100 * 0.10`
- Thresholds 55 / 45. Use case: Dev-set eval with reference but no MQM.
- Test: ρ=0.515, MAE=21.83, RMSE=25.26, TierAgree 52.33 %, mean 55.04.

### F4 AQI-MajorError (no MQM)
- `mx100 * 0.45 + xc100 * 0.40 + bert100 * 0.15`
- Thresholds 55 / 45. Use case: Publishing / legal gate — major errors only.
- Test: ρ=0.531, MAE=20.07, RMSE=23.74, TierAgree 53.67 %, mean 57.20.

### F5 AQI-TierAgree-v2 (uses MQM)
- `mx100 * 0.214 + xc100 * 0.212 + bert100 * 0.229 + mqm100 * 0.346` (weights = per-metric tier agreement)
- Thresholds 70 / 55. Use case: Research benchmarks.
- Test: ρ=0.623, MAE=13.07, RMSE=15.77, TierAgree 53.89 %, mean 68.88.

### F6 AQI-Harmonic-v2 (uses MQM)
- `3 / (1/mx_n + 1/xc_n + 1/mqm_n) * 100`
- Thresholds 55 / 25. Use case: Safety-first.
- Test: ρ=0.568, MAE=31.30, RMSE=35.54, TierAgree 56.44 %, mean 43.71.

### F7 AQI-NoMQM-Pro (no MQM)
- `mx100 * 0.35 + xc100 * 0.20 + bert100 * 0.45` (per calibration; impl shows `[0.4, 0.3, 0.3]`)
- Thresholds 55 / 45. Use case: Production AQI with reference but no MQM.
- Test: ρ=0.531, MAE=20.07, RMSE=23.74, TierAgree 53.67 %, mean 57.20 (identical to F4 — same impl).

### F8 AQI-RefFree-Pro (no MQM, no ref)
- `mx100 * 0.35 + ck100 * 0.60 + ter_inv*100 * 0.05` (per calibration; impl shows `[0.5, 0.3, 0.2]`)
- Thresholds 55 / 30. Use case: Fully ref-free production AQI.
- Test: ρ=0.448, MAE=22.03, RMSE=26.22, TierAgree 47.00 %, mean 54.81.

> Note: F7/F8 weight discrepancy between code and calibration JSON. Code path wins for the metrics above (impl loads from `calib['formulas']` if present).

---

## 4. Linear regression formulas (ridge / lasso / elasticnet)

Trained on full 3,450-row dataset (B2/B variants: 6,132 with synth augmentation). Targets z-scored; intercept ≈ residual mean. All test metrics on n=900. Formula strings copied verbatim from `aqi_artifacts/formulas/*.json`.

### Track A — predict `score` (residual after LP offset)

**A_ridge** (full 6 features)
```
AQI_residual = +70.0335 +0.5112*z(bert_xxl_f1) +0.8490*z(chrf) -1.4444*z(cometkiwi_xxl) -3.5837*z(metricx_hybrid_xxl) -3.4894*z(ter) +5.0031*z(xcomet)  +  LP_offset(lp)
```
Test: ρ=0.495, MAE=12.64, RMSE=16.28, TierAgree 52.4 %, major AUC 0.538.

| feat | coef (median) | CI low | CI high | sign-flip | drop |
|---|---|---|---|---|---|
| bert_xxl_f1 | +0.5112 | -1.394 | +1.972 | 0.291 | 0.000 |
| chrf | +0.8490 | -0.889 | +2.331 | 0.139 | 0.000 |
| cometkiwi_xxl | -1.4444 | -2.309 | -0.632 | 0.000 | 0.000 |
| metricx_hybrid_xxl | -3.5837 | -4.732 | -2.572 | 0.000 | 0.000 |
| ter | -3.4894 | -5.164 | -2.063 | 0.000 | 0.000 |
| xcomet | +5.0031 | +4.063 | +5.977 | 0.000 | 0.000 |

**A_lasso** (full 6 features)
```
AQI_residual = +70.0335 +0.0871*z(bert_xxl_f1) +0.5142*z(chrf) -1.4369*z(cometkiwi_xxl) -3.5906*z(metricx_hybrid_xxl) -3.8240*z(ter) +5.1016*z(xcomet)  +  LP_offset(lp)
```
Test: ρ=0.495, MAE=12.64, RMSE=16.25, TierAgree 52.6 %, major AUC 0.537.
Bert/chrf drop rates 0.383 / 0.257.

**A_elasticnet** (full 6 features)
```
AQI_residual = +70.0335 +0.2830*z(bert_xxl_f1) +0.7101*z(chrf) -1.4080*z(cometkiwi_xxl) -3.5477*z(metricx_hybrid_xxl) -3.5900*z(ter) +5.0094*z(xcomet)  +  LP_offset(lp)
```
Test: ρ=0.495, MAE=12.64, RMSE=16.26, TierAgree 52.7 %, major AUC 0.538.

**A_ridge_4feat** (drops bert_xxl_f1 + chrf)
```
AQI_residual = +70.0335 -1.4468*z(cometkiwi_xxl) -3.7466*z(metricx_hybrid_xxl) -4.5634*z(ter) +5.0760*z(xcomet)  +  LP_offset(lp)
```
Test: ρ=0.494, MAE=12.64, RMSE=16.27, TierAgree 52.2 %, major AUC 0.537.

**A_lasso_4feat**
```
AQI_residual = +70.0335 -1.4981*z(cometkiwi_xxl) -3.7449*z(metricx_hybrid_xxl) -4.6123*z(ter) +5.1629*z(xcomet)  +  LP_offset(lp)
```
Test: ρ=0.494, MAE=12.64, RMSE=16.29, TierAgree 52.2 %, major AUC 0.538.

**A_elasticnet_4feat**
```
AQI_residual = +70.0335 -1.4384*z(cometkiwi_xxl) -3.7346*z(metricx_hybrid_xxl) -4.5625*z(ter) +5.0808*z(xcomet)  +  LP_offset(lp)
```
Test: ρ=0.494, MAE=12.64, RMSE=16.27, TierAgree 52.2 %, major AUC 0.537.

### Track B1 — predict MQM penalty (transform applied)

**B1_ridge**
```
AQI_residual = +70.0335 -3.7310*z(bert_xxl_f1) +3.5781*z(chrf) -1.7937*z(cometkiwi_xxl) +3.9381*z(metricx_hybrid_xxl) +4.0974*z(ter) +5.1334*z(xcomet)  +  LP_offset(lp)
```
Test: ρ=0.492, MAE=12.73, RMSE=16.38, TierAgree 53.6 %, major AUC 0.538.

**B1_lasso**
```
AQI_residual = +70.0335 -3.9101*z(bert_xxl_f1) +3.6916*z(chrf) -1.8579*z(cometkiwi_xxl) +3.9605*z(metricx_hybrid_xxl) +4.1607*z(ter) +5.1823*z(xcomet)  +  LP_offset(lp)
```
Test: ρ=0.491, MAE=12.75, RMSE=16.41, TierAgree 54.1 %, major AUC 0.538.

**B1_elasticnet**
```
AQI_residual = +70.0335 -3.6979*z(bert_xxl_f1) +3.5599*z(chrf) -1.7900*z(cometkiwi_xxl) +3.9318*z(metricx_hybrid_xxl) +4.1009*z(ter) +5.1380*z(xcomet)  +  LP_offset(lp)
```
Test: ρ=0.492, MAE=12.73, RMSE=16.38, TierAgree 53.6 %, major AUC 0.538.

### Track B2 — synth-augmented (n_train=6,132)

**B2_ridge** (synth_metrics_synthetic=true)
```
AQI_residual = +50.5514 -8.7117*z(bert_xxl_f1) +14.6718*z(chrf) +3.8872*z(cometkiwi_xxl) -9.6078*z(metricx_hybrid_xxl) +5.4459*z(ter) +10.5157*z(xcomet)  +  LP_offset(lp)
```
Test: ρ=0.510, MAE=12.63, RMSE=16.05, TierAgree 50.8 %, major AUC 0.575.

**B2_lasso**
```
AQI_residual = +50.5514 -8.6024*z(bert_xxl_f1) +14.6311*z(chrf) +3.8469*z(cometkiwi_xxl) -9.5607*z(metricx_hybrid_xxl) +5.4779*z(ter) +10.5286*z(xcomet)  +  LP_offset(lp)
```
Test: ρ=0.510, MAE=12.63, RMSE=16.05, TierAgree 51.0 %, major AUC 0.575.

**B2_elasticnet**
```
AQI_residual = +50.5514 -8.3456*z(bert_xxl_f1) +14.3925*z(chrf) +4.0373*z(cometkiwi_xxl) -9.4255*z(metricx_hybrid_xxl) +5.4889*z(ter) +10.4573*z(xcomet)  +  LP_offset(lp)
```
Test: ρ=0.510, MAE=12.62, RMSE=16.04, TierAgree 50.8 %, major AUC 0.575.

### Track B — combined (transforms + synth, n_train=6,132)

**B_ridge**
```
AQI_residual = +50.5514 -0.8210*z(bert_xxl_f1) +12.0403*z(chrf) +3.7209*z(cometkiwi_xxl) +4.5096*z(metricx_hybrid_xxl) -8.9499*z(ter) +10.7045*z(xcomet)  +  LP_offset(lp)
```
Test: ρ=0.501, MAE=12.67, RMSE=16.13, TierAgree 50.6 %, major AUC 0.571.

**B_lasso**
```
AQI_residual = +50.5514 -0.7188*z(bert_xxl_f1) +11.9904*z(chrf) +3.6705*z(cometkiwi_xxl) +4.4246*z(metricx_hybrid_xxl) -9.0448*z(ter) +10.7622*z(xcomet)  +  LP_offset(lp)
```
Test: ρ=0.500, MAE=12.68, RMSE=16.15, TierAgree 50.6 %, major AUC 0.571.

**B_elasticnet**
```
AQI_residual = +50.5514 -0.6890*z(bert_xxl_f1) +11.8323*z(chrf) +3.8212*z(cometkiwi_xxl) +4.6146*z(metricx_hybrid_xxl) -8.9155*z(ter) +10.5981*z(xcomet)  +  LP_offset(lp)
```
Test: ρ=0.501, MAE=12.67, RMSE=16.12, TierAgree 50.6 %, major AUC 0.571.

### 4.1 Per-LP track-A formulas (separate fit per LP)

| LP_regressor | ρ | MAE | RMSE | n |
|---|---|---|---|---|
| cs→de_DE_A_ridge | 0.514 | 10.51 | 13.29 | 200 |
| cs→de_DE_A_lasso | 0.512 | 10.56 | 13.34 | 200 |
| cs→de_DE_A_elasticnet | 0.514 | 10.52 | 13.30 | 200 |
| en→cs_CZ_A_ridge | 0.434 | 9.63 | 12.34 | 200 |
| en→cs_CZ_A_lasso | 0.415 | 9.81 | 12.39 | 200 |
| en→cs_CZ_A_elasticnet | 0.426 | 9.70 | 12.35 | 200 |
| en→et_EE_A_ridge | 0.566 | 17.20 | 22.05 | 200 |
| en→et_EE_A_lasso | 0.574 | 17.38 | 22.33 | 200 |
| en→et_EE_A_elasticnet | 0.566 | 17.24 | 22.11 | 200 |
| en→ru_RU_A_ridge | 0.352 | 13.89 | 17.69 | 300 |
| en→ru_RU_A_lasso | 0.359 | 13.86 | 17.54 | 300 |
| en→ru_RU_A_elasticnet | 0.357 | 13.87 | 17.65 | 300 |

Per-LP intercepts: cs→de_DE 79.12, en→cs_CZ 76.85, en→et_EE 54.76, en→ru_RU 75.29.

Full per-LP formula strings: see [aqi_artifacts/formulas_per_lp/](aqi_artifacts/formulas_per_lp/). Each `*.json` has `formula_string`, coefficients, CI, test_metrics.

---

## 5. sklearn ML zoo (M1–M7) — metrics-only 6-feature inputs

CV from `model_leaderboard.csv` (5-fold on full 3,450), Test from `test_eval_models.csv` (n=900). Models pickled at `aqi_artifacts/models/*.pkl`.

### Task A — `A_score_reg` (regress raw human `score`)

| model | CV MAE | CV RMSE | CV ρ | CV TierAgree % | Test MAE | Test RMSE | Test ρ | Test TierAgree % | size KB | infer ms/1k |
|---|---|---|---|---|---|---|---|---|---|---|
| M1_Ridge | 14.452 | 18.195 | 0.534 | 47.54 | 12.733 | 16.067 | 0.522 | 48.56 | 1.1 | 0.37 |
| M2_RandomForest | 13.779 | 17.520 | 0.549 | 51.07 | 12.673 | 16.324 | 0.515 | 52.44 | 85,819 | 53.0 |
| M3_HistGB | 13.997 | 18.038 | 0.526 | 52.90 | 12.961 | 16.856 | 0.494 | 52.78 | 691 | 30.5 |
| M4_LightGBM | 14.007 | 18.064 | 0.523 | 52.38 | 12.857 | 16.768 | 0.507 | 53.22 | 1,080 | 10.0 |
| M5_XGBoost | 13.825 | 17.688 | 0.545 | 52.52 | 12.599 | 16.397 | 0.515 | 52.56 | 652 | 2.4 |
| M6_MLP | 13.780 | 17.491 | 0.550 | 49.74 | **12.324** | **16.070** | **0.539** | 53.11 | 42 | 0.86 |
| M7_KNN | 13.733 | 17.596 | 0.546 | 52.12 | 12.546 | 16.300 | 0.517 | 51.78 | 233 | 21.8 |

### Task B1 — `B1_mqm_penalty_reg` (regress MQM penalty)

| model | CV MAE | CV RMSE | CV ρ | Test MAE_vs_mqm | Test ρ_vs_mqm |
|---|---|---|---|---|---|
| M1_Ridge | 4.883 | 6.790 | 0.427 | 3.996 | 0.399 |
| M2_RandomForest | 4.824 | 6.678 | 0.433 | 4.308 | 0.334 |
| M3_HistGB | 4.983 | 6.917 | 0.389 | 4.216 | 0.298 |
| M4_LightGBM | 4.968 | 6.909 | 0.382 | 4.248 | 0.316 |
| M5_XGBoost | 4.880 | 6.826 | 0.416 | 4.118 | 0.338 |
| M6_MLP | 4.802 | 6.735 | 0.429 | **3.970** | **0.407** |
| M7_KNN | 4.814 | 6.707 | 0.429 | 4.073 | 0.372 |

### Task B2 — `B2_has_major_clf` (binary: any major error?)

| model | CV AUC | CV Acc | CV F1 | Test AUC | Test Acc | Test F1 |
|---|---|---|---|---|---|---|
| M1_LogReg | 0.690 | 0.665 | 0.463 | 0.649 | 0.701 | 0.390 |
| M2_RandomForest | 0.685 | 0.661 | 0.511 | 0.637 | 0.666 | 0.399 |
| M3_HistGB | 0.653 | 0.644 | 0.506 | 0.638 | 0.650 | 0.393 |
| M4_LightGBM | 0.662 | 0.646 | 0.506 | 0.653 | 0.667 | 0.409 |
| M5_XGBoost | 0.676 | 0.657 | 0.505 | 0.646 | 0.668 | 0.378 |
| M6_MLP | 0.665 | 0.663 | 0.468 | **0.664** | 0.702 | 0.404 |
| M7_KNN | 0.676 | 0.656 | 0.498 | 0.652 | 0.682 | 0.409 |

### Task B3 — `B3_severity_3cls` (clean / minor / major)

| model | CV Acc | CV MacroF1 | Test Acc | Test MacroF1 |
|---|---|---|---|---|
| M1_LogReg | 0.562 | 0.413 | 0.530 | 0.371 |
| M2_RandomForest | 0.558 | 0.460 | 0.534 | 0.401 |
| M3_HistGB | 0.534 | 0.452 | 0.490 | 0.383 |
| M4_LightGBM | 0.541 | 0.458 | 0.539 | **0.424** |
| M5_XGBoost | 0.553 | 0.467 | 0.511 | 0.384 |
| M6_MLP | 0.558 | 0.411 | **0.559** | 0.393 |
| M7_KNN | 0.565 | 0.462 | 0.482 | 0.362 |

---

## 6. Step-1 legacy LinReg/RF feature analysis

Source: `aqi_ml_results.json` → `step1_linear` + `step1_rf`. Single LinReg + RF fit on raw 6 features predicting `score`, used to surface raw weights for AQI design.

| metric | LinReg coef (raw) | sign | LinReg norm % | RF importance % |
|---|---|---|---|---|
| bert_xxl_f1 | +9.97 | + higher better | 4.27 | 12.72 |
| chrf | +0.086 | + higher better | 7.75 | 14.15 |
| cometkiwi_xxl | -20.25 | - lower better | 15.80 | 14.08 |
| metricx_hybrid_xxl | -2.32 | - lower better | **38.65** | **33.68** |
| ter | -0.081 | - lower better | 9.60 | 12.33 |
| xcomet | +23.76 | + higher better | 23.94 | 13.05 |

5-fold CV: LinReg MAE 14.45 / RMSE 18.20; RF MAE 13.78 / RMSE 17.53.

Threshold optimization (Youden J on `has_major`, source `step2_thresholds`):
- xcomet: AUC 0.710, best thr 0.672 (sens 0.722, spec 0.584).
- metricx: AUC 0.742, best thr 4.656 inverted (sens 0.713, spec 0.668).

Blind-spot scan (predicted minus human |delta| > 15 over 3,450 segments): 103 blind cases (3.0 %), no significant Flesch / lex-density difference vs normal (p=0.83 / 0.13).

---

## 7. random_forest_aqi_model.pkl

Standalone pickle at `aqi_artifacts/random_forest_aqi_model.pkl` — RF on 6 metrics → `score`. Same training run as the step1 RF above (CV MAE 13.78 / RMSE 17.53). Not in the master leaderboard CSV (covered by `A_score_reg__M2_RandomForest` row, which was retrained inside the M1–M7 grid).

---

## 8. Inter-metric & vs-target correlations (3,450-row training set)

From `aqi_v2_calibration.json` → `correlations`.

| metric | ρ vs score | ρ vs mqm | ρ vs n_major |
|---|---|---|---|
| bert_xxl_f1 | +0.406 | -0.180 | -0.148 |
| chrf | +0.352 | -0.127 | -0.108 |
| cometkiwi_xxl | +0.084 | -0.062 | -0.086 |
| metricx_hybrid_xxl | -0.485 | +0.391 | +0.306 |
| ter | -0.333 | +0.137 | +0.100 |
| xcomet | +0.413 | -0.357 | -0.288 |

Inter-metric: bert↔chrf 0.85, bert↔ter -0.80, chrf↔ter -0.85, mx↔xc -0.70 (motivates "TER-drop" 4-feat variants).

---

## Footer — where things live

- Linear formula JSONs → [aqi_artifacts/formulas/](aqi_artifacts/formulas/), [aqi_artifacts/formulas_per_lp/](aqi_artifacts/formulas_per_lp/)
- ML pickles → [aqi_artifacts/models/](aqi_artifacts/models/)
- Test eval CSVs → [aqi_artifacts/test_eval_*.csv](aqi_artifacts/)
- Producer scripts: [analysis/aqi_test_evaluation.py](analysis/aqi_test_evaluation.py), [analysis/aqi_models_train.py](analysis/aqi_models_train.py), [analysis/aqi_formula_trainer.py](analysis/aqi_formula_trainer.py), [analysis/aqi_v2_calibration.py](analysis/aqi_v2_calibration.py), [analysis/aqi_ml_pipeline.py](analysis/aqi_ml_pipeline.py)
- HTML dashboards (visual summaries): [analysis_reports/04_comprehensive_analysis.html](analysis_reports/04_comprehensive_analysis.html), [analysis_reports/05_test_set_evaluation.html](analysis_reports/05_test_set_evaluation.html), [analysis_reports/06_full_aqi_evaluation.html](analysis_reports/06_full_aqi_evaluation.html)
- Neural (excluded) → see [MODELS_FULL_DATA.md](MODELS_FULL_DATA.md)
