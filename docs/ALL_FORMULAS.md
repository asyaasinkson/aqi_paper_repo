# All AQI Formulas — Consolidated

Single reference. Every formula we tested. Source files: `AQI_METHODOLOGY_v2.md`, `MODELS_METRICS_ONLY.md`, `MODELS_FULL_DATA.md`, `AQI_FORMULAS_PER_LP.md`, `AQI_Update_RU.md`, `aqi_artifacts/formulas/`, `aqi_artifacts/formulas_per_lp/`, `analysis/aqi_v2_calibration.json`.

Test metrics on n=900 holdout (15% stratified, seed 42). LP breakdown: cs→de 200, en→cs 200, en→et 200, en→ru 300.

---

## 0. Building blocks

6 metrics: `bert_xxl_f1`, `chrf`, `cometkiwi_xxl`, `metricx_hybrid_xxl`, `ter`, `xcomet`.

Normalisations (higher = better):
```
ck100   = cometkiwi_xxl × 100              ck_n   = cometkiwi_xxl
mx100   = clip(100 − metricx × 20, 0, 100) mx_n   = exp(-metricx / 3)
xc100   = xcomet × 100                     xc_n   = xcomet
bert100 = bert_xxl_f1 × 100                bert_n = bert_xxl_f1
chrf100 = chrf                             chrf_n = chrf / 100
mqm100  = clip(100 − mqm_penalty × 2, 0, 100)   mqm_n = exp(-mqm_penalty / 25)
```

MQM penalty:
```
pen = Σ minor·1 + major·5    (per annotator)
mqm_penalty = mean(pen_ann1, pen_ann2)
```

LP offsets (added to residual predictions):
- cs→de_DE: **+12.08**
- en→cs_CZ: **+10.78**
- en→et_EE: **−3.94**
- en→ru_RU: **+4.57**

---

## 1. Legacy closed-form formulas (no fitting)

Tier thresholds 85 / 60. `*_n` min-max [0,1] across eval set.

| Formula | Expression | MQM | Test ρ | MAE | TierAgree |
|---|---|---|---:|---:|---:|
| AQI-Auto | `sqrt(ck_n · mx_n) × 100` | no | 0.534 | 31.53 | 31.4% |
| AQI-Neural | `(ck_n · mx_n · xc_n)^(1/3) × 100` | no | 0.541 | 25.63 | 33.6% |
| AQI-Robust | `median([ck_n, mx_n, xc_n, bert_n, chrf_n, ter_n]) × 100` | no | 0.463 | 19.06 | 39.4% |
| AQI-Auto-v2 | `(ck_n^0.6 · mx_n^0.4) × 100` | no | 0.530 | 27.27 | 33.0% |
| AQI-MQM | `ck100·0.35 + mx100·0.25 + mqm100·0.40` | **yes** | 0.587 | 13.60 | 48.0% |
| AQI-Comp (TER-drop) | `(chrf_n · bert_n · xc_n · mx_n · mqm_n)^(1/5) × 100` | **yes** | 0.608 | 20.52 | 37.0% |
| AQI-Harmonic | `3 / (1/ck_n + 1/mx_n + 1/mqm_n) × 100` | **yes** | 0.570 | 30.77 | 33.2% |
| AQI-TierOpt | grid-searched weighted arithmetic | yes | — | — | ~55% |
| AQI-TierAgreement | `Σ wᵢ·normᵢ × 100`, w = tier-agreement rate | no | — | — | ~40% |

TER dropped from AQI-Comp: |ρ| 0.85 with chrF, 0.80 with BERT → triple-counted surface signal.

---

## 2. v2 weighted formulas (F1–F8)

Weights+thresholds via joint grid search (step 0.05, `bad_cut < good_cut`), maximising tier agreement.

### F1 AQI-Core *(primary, recommended)*
```
score = mx100·0.30 + xc100·0.05 + mqm100·0.65
```
(calibration JSON: `[0.30, 0.00, 0.70]`; impl: `[0.30, 0.05, 0.65]`)
Thresholds **70 / 55**. MQM required. N=2,850.
- TierAgree (3,450 full): **63.7%**
- Test (n=900): ρ=**0.668**, MAE=12.32, RMSE=15.10, TierAgree 53.6%, mean 70.29.
- Use: final QA gate.

### F1 AQI-Core + LP
```
score = F1(...) + LP_offset(lp)
```
- Test: ρ=0.667, MAE=11.24, RMSE=14.38, TierAgree 51.6%, mean 76.02.
- Use: cross-LP dashboards.

### F2 AQI-RefFree-v2
```
score = mx100·0.70 + ck100·0.30
```
(also seen `MX 0.40 / CK 0.60` in catalog; impl uses 0.70/0.30)
Thresholds **55 / 30**. No MQM, no ref. N=3,450.
- TierAgree 48.9%; Test ρ=0.448, MAE=21.93, RMSE=26.31, TierAgree 47.1%.
- Use: pre-screening batches.

### F3 AQI-Ref-NoMQM
```
score = xc100·0.60 + mx100·0.30 + chrf100·0.10
```
(catalog: `xC 0.40 / MX 0.15 / chrF 0.45`; impl: 0.60/0.30/0.10)
Thresholds **55 / 45**. No MQM, ref required. N=3,450.
- TierAgree 52.6%; Test ρ=0.515, MAE=21.83, RMSE=25.26.
- Use: dev-set eval.

### F4 AQI-MajorError
```
score = mx100·0.45 + xc100·0.40 + bert100·0.15
```
(catalog: `MX 0.35 / xC 0.20 / BERT 0.45`; impl: 0.45/0.40/0.15)
Thresholds **55 / 45**. N=3,450.
- TierAgree 53.5%; Test ρ=0.531, MAE=20.07, RMSE=23.74.
- Use: publishing/legal gate.

### F5 AQI-TierAgree-v2
```
score = mx100·0.214 + xc100·0.212 + bert100·0.229 + mqm100·0.346
```
Weights = per-metric tier-agreement rates. Thresholds **70 / 55**. N=2,850.
- TierAgree 59.2%; Test ρ=0.623, MAE=13.07, RMSE=15.77, TierAgree 53.9%.
- Use: research benchmarks / transparent weights.

### F6 AQI-Harmonic-v2
```
score = 3 / (1/mx_n + 1/xc_n + 1/mqm_n) × 100
```
Equal-weight harmonic. Thresholds **55 / 25**. N=2,850.
- TierAgree 51.6%; Test ρ=0.568, MAE=31.30, RMSE=35.54, TierAgree 56.4%.
- Use: safety-first / penalise worst component.

### F7 AQI-NoMQM-Pro
```
score = mx100·0.35 + xc100·0.20 + bert100·0.45    (calib JSON)
     or mx100·0.40 + xc100·0.30 + bert100·0.30    (impl)
```
Thresholds 55 / 45. Test ρ=0.531, MAE=20.07, TierAgree 53.7% (identical to F4 in impl).

### F8 AQI-RefFree-Pro
```
score = mx100·0.35 + ck100·0.60 + ter_inv100·0.05   (calib JSON)
     or mx100·0.50 + ck100·0.30 + ter_inv100·0.20   (impl)
```
Thresholds 55 / 30. Test ρ=0.448, MAE=22.03, TierAgree 47.0%.

---

## 3. Linear regression formulas (global, 6 features)

Trained on full 3,450; intercept = residual mean (+70.0335); features z-scored. Add `LP_offset(lp)`.

### Track A — predict `score`

**A_ridge**
```
AQI_residual = +70.0335 +0.5112·z(bert_xxl_f1) +0.8490·z(chrf) -1.4444·z(cometkiwi_xxl)
              -3.5837·z(metricx_hybrid_xxl) -3.4894·z(ter) +5.0031·z(xcomet) + LP_offset(lp)
```
Test ρ=0.495, MAE=12.64, RMSE=16.28, TierAgree 52.4%, major AUC 0.538.

**A_lasso**
```
AQI_residual = +70.0335 +0.0871·z(bert_xxl_f1) +0.5142·z(chrf) -1.4369·z(cometkiwi_xxl)
              -3.5906·z(metricx_hybrid_xxl) -3.8240·z(ter) +5.1016·z(xcomet) + LP_offset(lp)
```
Test ρ=0.495, MAE=12.64, RMSE=16.25, TierAgree 52.6%.

**A_elasticnet**
```
AQI_residual = +70.0335 +0.2830·z(bert_xxl_f1) +0.7101·z(chrf) -1.4080·z(cometkiwi_xxl)
              -3.5477·z(metricx_hybrid_xxl) -3.5900·z(ter) +5.0094·z(xcomet) + LP_offset(lp)
```
Test ρ=0.495, MAE=12.64, RMSE=16.26, TierAgree 52.7%.

### Track A — 4-feature (bert + chrf dropped)

**A_ridge_4feat**
```
AQI_residual = +70.0335 -1.4468·z(cometkiwi_xxl) -3.7466·z(metricx_hybrid_xxl)
              -4.5634·z(ter) +5.0760·z(xcomet) + LP_offset(lp)
```
Test ρ=0.494, MAE=12.64, RMSE=16.27, TierAgree 52.2%.

**A_lasso_4feat**
```
AQI_residual = +70.0335 -1.4981·z(cometkiwi_xxl) -3.7449·z(metricx_hybrid_xxl)
              -4.6123·z(ter) +5.1629·z(xcomet) + LP_offset(lp)
```

**A_elasticnet_4feat**
```
AQI_residual = +70.0335 -1.4384·z(cometkiwi_xxl) -3.7346·z(metricx_hybrid_xxl)
              -4.5625·z(ter) +5.0808·z(xcomet) + LP_offset(lp)
```

### Track B1 — predict MQM penalty (transform-based)

**B1_ridge**
```
AQI_residual = +70.0335 -3.7310·z(bert_xxl_f1) +3.5781·z(chrf) -1.7937·z(cometkiwi_xxl)
              +3.9381·z(metricx_hybrid_xxl) +4.0974·z(ter) +5.1334·z(xcomet) + LP_offset(lp)
```
Test ρ=0.492, MAE=12.73, TierAgree 53.6%.

**B1_lasso**
```
AQI_residual = +70.0335 -3.9101·z(bert_xxl_f1) +3.6916·z(chrf) -1.8579·z(cometkiwi_xxl)
              +3.9605·z(metricx_hybrid_xxl) +4.1607·z(ter) +5.1823·z(xcomet) + LP_offset(lp)
```

**B1_elasticnet**
```
AQI_residual = +70.0335 -3.6979·z(bert_xxl_f1) +3.5599·z(chrf) -1.7900·z(cometkiwi_xxl)
              +3.9318·z(metricx_hybrid_xxl) +4.1009·z(ter) +5.1380·z(xcomet) + LP_offset(lp)
```

### Track B2 — synth-augmented (n_train=6,132), intercept +50.5514

**B2_ridge**
```
AQI_residual = +50.5514 -8.7117·z(bert_xxl_f1) +14.6718·z(chrf) +3.8872·z(cometkiwi_xxl)
              -9.6078·z(metricx_hybrid_xxl) +5.4459·z(ter) +10.5157·z(xcomet) + LP_offset(lp)
```
Test ρ=0.510, MAE=12.63, TierAgree 50.8%, major AUC 0.575.

**B2_lasso**
```
AQI_residual = +50.5514 -8.6024·z(bert_xxl_f1) +14.6311·z(chrf) +3.8469·z(cometkiwi_xxl)
              -9.5607·z(metricx_hybrid_xxl) +5.4779·z(ter) +10.5286·z(xcomet) + LP_offset(lp)
```

**B2_elasticnet**
```
AQI_residual = +50.5514 -8.3456·z(bert_xxl_f1) +14.3925·z(chrf) +4.0373·z(cometkiwi_xxl)
              -9.4255·z(metricx_hybrid_xxl) +5.4889·z(ter) +10.4573·z(xcomet) + LP_offset(lp)
```

### Track B — combined transforms + synth, intercept +50.5514

**B_ridge**
```
AQI_residual = +50.5514 -0.8210·z(bert_xxl_f1) +12.0403·z(chrf) +3.7209·z(cometkiwi_xxl)
              +4.5096·z(metricx_hybrid_xxl) -8.9499·z(ter) +10.7045·z(xcomet) + LP_offset(lp)
```
Test ρ=0.501, MAE=12.67, TierAgree 50.6%.

**B_lasso**
```
AQI_residual = +50.5514 -0.7188·z(bert_xxl_f1) +11.9904·z(chrf) +3.6705·z(cometkiwi_xxl)
              +4.4246·z(metricx_hybrid_xxl) -9.0448·z(ter) +10.7622·z(xcomet) + LP_offset(lp)
```

**B_elasticnet**
```
AQI_residual = +50.5514 -0.6890·z(bert_xxl_f1) +11.8323·z(chrf) +3.8212·z(cometkiwi_xxl)
              +4.6146·z(metricx_hybrid_xxl) -8.9155·z(ter) +10.5981·z(xcomet) + LP_offset(lp)
```

---

## 4. Per-LP linear formulas (independent fit per LP)

Per-LP intercepts replace global +70.0335. Coefficient signs can flip across LPs.

### cs→de_DE (n_test=200, intercept +79.1242)

**ridge** — ρ=0.514, MAE=10.51, RMSE=13.29
```
AQI_residual = +79.1242 -7.0530·z(bert_xxl_f1) +8.6598·z(chrf) +3.7808·z(cometkiwi_xxl)
              -4.3456·z(metricx_hybrid_xxl) +1.9174·z(ter) +3.9580·z(xcomet) + LP_offset(lp)
```

**lasso** — ρ=0.512, MAE=10.56, RMSE=13.34
```
AQI_residual = +79.1242 -7.6121·z(bert_xxl_f1) +9.3541·z(chrf) +3.8524·z(cometkiwi_xxl)
              -4.3671·z(metricx_hybrid_xxl) +2.1342·z(ter) +3.9929·z(xcomet) + LP_offset(lp)
```

**elasticnet** — ρ=0.514, MAE=10.52, RMSE=13.30
```
AQI_residual = +79.1242 -7.1343·z(bert_xxl_f1) +8.7806·z(chrf) +3.7935·z(cometkiwi_xxl)
              -4.3464·z(metricx_hybrid_xxl) +1.9564·z(ter) +3.9701·z(xcomet) + LP_offset(lp)
```

### en→cs_CZ (n_test=200, intercept +76.8545)

**ridge** — ρ=0.434, MAE=9.63, RMSE=12.34
```
AQI_residual = +76.8545 +0.3431·z(bert_xxl_f1) +0.5800·z(chrf) +1.1570·z(cometkiwi_xxl)
              -3.9410·z(metricx_hybrid_xxl) -0.3416·z(ter) +1.0798·z(xcomet) + LP_offset(lp)
```

**lasso** — ρ=0.415, MAE=9.81, RMSE=12.39
```
AQI_residual = +76.8545 +0.0000·z(bert_xxl_f1) +0.2298·z(chrf) +0.9644·z(cometkiwi_xxl)
              -4.3852·z(metricx_hybrid_xxl) +0.0000·z(ter) +0.8050·z(xcomet) + LP_offset(lp)
```

**elasticnet** — ρ=0.426, MAE=9.70, RMSE=12.35
```
AQI_residual = +76.8545 +0.1858·z(bert_xxl_f1) +0.4338·z(chrf) +1.0880·z(cometkiwi_xxl)
              -4.0550·z(metricx_hybrid_xxl) -0.2239·z(ter) +1.0022·z(xcomet) + LP_offset(lp)
```

### en→et_EE (n_test=200, intercept +54.7583)

**ridge** — ρ=0.566, MAE=17.20, RMSE=22.05
```
AQI_residual = +54.7583 +4.6591·z(bert_xxl_f1) +1.9890·z(chrf) +1.5490·z(cometkiwi_xxl)
              -4.1881·z(metricx_hybrid_xxl) -1.9584·z(ter) +2.9038·z(xcomet) + LP_offset(lp)
```

**lasso** — ρ=0.574, MAE=17.38, RMSE=22.33
```
AQI_residual = +54.7583 +7.1595·z(bert_xxl_f1) +0.0000·z(chrf) +1.3023·z(cometkiwi_xxl)
              -4.4226·z(metricx_hybrid_xxl) -0.9908·z(ter) +2.7858·z(xcomet) + LP_offset(lp)
```

**elasticnet** — ρ=0.566, MAE=17.24, RMSE=22.11
```
AQI_residual = +54.7583 +4.9832·z(bert_xxl_f1) +1.7614·z(chrf) +1.4939·z(cometkiwi_xxl)
              -4.1714·z(metricx_hybrid_xxl) -1.8730·z(ter) +2.8736·z(xcomet) + LP_offset(lp)
```

### en→ru_RU (n_test=300, intercept +75.2850)

**ridge** — ρ=0.352, MAE=13.89, RMSE=17.69
```
AQI_residual = +75.2850 +1.1712·z(bert_xxl_f1) -2.5360·z(chrf) +0.0929·z(cometkiwi_xxl)
              -3.9242·z(metricx_hybrid_xxl) -4.0329·z(ter) +3.8919·z(xcomet) + LP_offset(lp)
```

**lasso** — ρ=0.359, MAE=13.86, RMSE=17.54  *(L1 → bert, ck = 0)*
```
AQI_residual = +75.2850 +0.0000·z(bert_xxl_f1) -2.8921·z(chrf) +0.0000·z(cometkiwi_xxl)
              -4.0148·z(metricx_hybrid_xxl) -4.1165·z(ter) +3.9346·z(xcomet) + LP_offset(lp)
```

**elasticnet** — ρ=0.357, MAE=13.87, RMSE=17.65  *(L1 → ck = 0)*
```
AQI_residual = +75.2850 +0.8918·z(bert_xxl_f1) -1.9276·z(chrf) +0.0000·z(cometkiwi_xxl)
              -3.8569·z(metricx_hybrid_xxl) -3.4646·z(ter) +3.8753·z(xcomet) + LP_offset(lp)
```

---

## 5. Operational rule-based gates (single-metric)

From ROC threshold optimisation (Youden J on `has_major`):

| Rule | AUC | Threshold | Sens | Spec | Use |
|---|---:|---|---:|---:|---|
| Auto-approve `xcomet ≥ 0.672` | 0.710 | 0.672 | 0.722 | 0.584 | Skip review |
| Flag-for-review `metricx > 4.656` | 0.742 | 4.656 inv. | 0.713 | 0.668 | Send to human |
| Has-major detection `metricx ≤ 4.79` | 0.673 | 4.79 | — | — | Beats LogReg ML AUC 0.630 |

**Rule beats classifier** for major-error detection — use simple thresholds, not trained binary models.

---

## 6. ML models (formulas implicit in pickled weights)

Not closed-form but trained on same 6 features. 5-fold CV seed 42. Pickles at `aqi_artifacts/models/`.

### Task A — score regression

| model | CV MAE | CV ρ | Test MAE | Test ρ | Test TierAgree | size KB |
|---|---:|---:|---:|---:|---:|---:|
| M1_Ridge | 14.45 | 0.534 | 12.73 | 0.522 | 48.6% | 1.1 |
| M2_RandomForest | 13.78 | 0.549 | 12.67 | 0.515 | 52.4% | 85,819 |
| M3_HistGB | 14.00 | 0.526 | 12.96 | 0.494 | 52.8% | 691 |
| M4_LightGBM | 14.01 | 0.523 | 12.86 | 0.507 | 53.2% | 1,080 |
| M5_XGBoost | 13.83 | 0.545 | 12.60 | 0.515 | 52.6% | 652 |
| **M6_MLP** | 13.78 | 0.550 | **12.32** | **0.539** | 53.1% | 42 |
| M7_KNN | 13.73 | 0.546 | 12.55 | 0.517 | 51.8% | 233 |

### Task B1 — MQM penalty regression

| model | CV MAE | CV ρ | Test MAE | Test ρ |
|---|---:|---:|---:|---:|
| M1_Ridge | 4.88 | 0.427 | 4.00 | 0.399 |
| M2_RandomForest | 4.82 | 0.433 | 4.31 | 0.334 |
| M3_HistGB | 4.98 | 0.389 | 4.22 | 0.298 |
| **M4_LightGBM** *(leaderboard winner)* | 4.97 | 0.382 | 4.25 | 0.316 |
| M5_XGBoost | 4.88 | 0.416 | 4.12 | 0.338 |
| M6_MLP | 4.80 | 0.429 | **3.97** | **0.407** |
| M7_KNN | 4.81 | 0.429 | 4.07 | 0.372 |

### Task B2 — has-major binary

| model | CV AUC | Test AUC | Test F1 |
|---|---:|---:|---:|
| **M1_LogReg** *(winner)* | 0.690 | 0.649 | 0.390 |
| M2_RandomForest | 0.685 | 0.637 | 0.399 |
| M3_HistGB | 0.653 | 0.638 | 0.393 |
| M4_LightGBM | 0.662 | 0.653 | 0.409 |
| M5_XGBoost | 0.676 | 0.646 | 0.378 |
| M6_MLP | 0.665 | **0.664** | 0.404 |
| M7_KNN | 0.676 | 0.652 | 0.409 |

### Task B3 — severity 3-class (clean / minor / major)

| model | CV MacroF1 | Test MacroF1 | Test Acc |
|---|---:|---:|---:|
| M1_LogReg | 0.413 | 0.371 | 0.530 |
| M2_RandomForest | 0.460 | 0.401 | 0.534 |
| M3_HistGB | 0.452 | 0.383 | 0.490 |
| **M4_LightGBM** | 0.458 | **0.424** | 0.539 |
| M5_XGBoost | 0.467 | 0.384 | 0.511 |
| M6_MLP *(CV-winner)* | 0.411 | 0.393 | **0.559** |
| M7_KNN | 0.462 | 0.362 | 0.482 |

### Step-1 LinReg + RF (raw 6 features → score)

| metric | LinReg raw coef | LinReg norm % | RF importance % |
|---|---:|---:|---:|
| bert_xxl_f1 | +9.97 | 4.3 | 12.7 |
| chrf | +0.086 | 7.8 | 14.2 |
| cometkiwi_xxl | −20.25 | 15.8 | 14.1 |
| metricx_hybrid_xxl | −2.32 | **38.7** | **33.7** |
| ter | −0.081 | 9.6 | 12.3 |
| xcomet | +23.76 | 23.9 | 13.1 |

5-fold CV: LinReg MAE 14.45 / RMSE 18.20; RF MAE 13.78 / RMSE 17.53.

---

## 7. Neural models (text + metrics, not closed-form)

### v1 — late-fusion MLP, ~780-d
- src + tgt MiniLM (384-d each) + |src−tgt| + src·tgt + 6 metrics
- Hidden 256, dropout 0.2, HuberLoss, AdamW lr 1e-3, 20 epochs
- Val pearson **0.669**

### v2 — ResMLP cross-encoded pair, 2,319-d
- mpnet `[src </s></s> tgt]` (768) + src/tgt MiniLM (384·2) + |src−tgt| + src·tgt (384·2) + cos + len(3) + LP onehot(5) + 6 metrics
- ResHead: Linear → N×(LN + 2·Linear + GELU + Dropout) → 2-layer head
- Optuna 60 trials, 3-fold CV; final 5-fold ensemble
- Best: hidden=512, n_blocks=3, dropout=0.33, lr=2.4e-3, wd=2.8e-6, batch=128
- Test pearson **0.630**, spearman 0.648, kendall 0.469, MAE 12.58

### v3 — ResMLP + ref + error feats, 3,483-d *(current best, leakage caveat)*
- v2 features + ref MiniLM (384) + |ref−tgt|, ref·tgt (384·2) + 3 cosines + 6 length feats + domain onehot(3) + **4 error-count feats (n_minor, n_major, marked chars, has_errors)**
- Same ResHead, larger grid (hidden ≤1024, blocks ≤5)
- Optuna 80 trials, 3-fold CV; final 5-fold ensemble
- Best: hidden=1024, n_blocks=4, dropout=0.29, lr=2.2e-3, wd=4.3e-4, batch=128
- Test pearson **0.803**, spearman 0.799, kendall 0.608, MAE **9.42**

**Caveat:** error-count feats derived from same-segment human annotations → label leakage. Ablation `USE_ERROR_FEATS=0` required for honest v3 vs v2 comparison.

---

## 8. Master test leaderboard (Spearman ρ vs human score, n=900)

| # | predictor | ρ | uses MQM |
|---:|---|---:|:---:|
| 1 | F1 AQI-Core | 0.668 | yes |
| 2 | F1 AQI-Core + LP | 0.667 | yes |
| 3 | F5 AQI-TierAgree-v2 | 0.623 | yes |
| 4 | AQI-Comp legacy v2 | 0.608 | yes |
| 5 | AQI-MQM legacy | 0.587 | yes |
| 6 | AQI-Harmonic legacy | 0.570 | yes |
| 7 | F6 AQI-Harmonic-v2 | 0.568 | yes |
| 8 | AQI-Neural legacy | 0.541 | no |
| 9 | M6 MLP score-reg | 0.539 | no |
| 10 | M1 LogReg B2 | 0.536 | no |
| 11 | AQI-Auto legacy | 0.534 | no |
| 12 | F7 AQI-NoMQM-Pro | 0.531 | no |
| 13 | F4 AQI-MajorError | 0.531 | no |
| 14 | AQI-Auto-v2 legacy | 0.530 | no |
| 15 | M1 Ridge A | 0.522 | no |
| 16 | M1 Ridge B1 | 0.519 | no |
| 17 | F3 AQI-Ref-NoMQM | 0.515 | no |
| 18 | F2 AQI-RefFree-v2 | 0.448 | no |
| 19 | F8 AQI-RefFree-Pro | 0.448 | no |

Neural models (separate doc): v3=0.799, v2=0.648, v1=0.637 (val).

---

## 9. Key recommendations

| Job | Formula/Model |
|---|---|
| Best when MQM available | **F1 AQI-Core** |
| Cross-LP comparison | F1 AQI-Core + LP |
| Pre-screening (no MQM, no ref) | F2 AQI-RefFree-v2 |
| Dev set (ref but no MQM) | F3 AQI-Ref-NoMQM |
| Major-error gate | rule `metricx ≤ 4.79` (beats trained classifier) |
| Auto-approve gate | rule `xcomet ≥ 0.672` |
| Score regression production | M6_MLP (42 KB, MAE 12.32) or M3_HistGB (691 KB) |
| Severity tier production | M6_MLP B3 (36 KB) |
| Maximum accuracy (with text) | neural v3 (after err-feat ablation) |

**Ceiling:** inter-annotator r=0.425 → tier-agreement ceiling ~65–70%. F1 hits 63.7% (within 2 pp). No formula or model can pass this without reducing annotator noise.
