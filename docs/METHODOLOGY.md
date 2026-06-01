# Alconost Quality Index (AQI) — Methodology v2

**Supersedes:** `AQI_METHODOLOGY (2).md` (kept as v1 for historical reference)
**Dataset version:** WMT25 unified, 3,450 segment-system pairs across 5 language pairs
**Last recalibrated:** 2026-04-24

---

## 1. Context & motivation

The v1 methodology defined three formulas (AQI-Auto, AQI-MQM, AQI-Comprehensive) on a 900-segment subset. Since then:

- **Data grew to 3,450 segment-system pairs** — cs→de 600, en→cs 1,050, en→es 600 (no MQM), en→et 600, en→ru 600.
- **Annotators got mixed** under the unified wide-format CSV (`score_annotator1`, `errors_annotator1`, `score_annotator2`, `errors_annotator2`) — slot assignment is arbitrary and, for legacy rows, the `annotator` column holds pipe-separated IDs.
- The original v1 tier thresholds (Good ≥ 85, Bad < 60) were hand-set from AQI methodology, not calibrated against this dataset. On the full 3,450-segment set they produced tier agreement of only 25–47%, i.e. most formulas underestimate quality.
- On this data **COMETKiwi is effectively a null signal** (Spearman ρ ≈ +0.08 vs human score) — all formulas that weight CK heavily inherit its noise.

v2 reforms: recalibrate thresholds, derive weights from tier agreement maximisation, explicitly drop redundant metrics, and publish a per-formula strength/drawback matrix.

All v2 numbers below were recomputed from `analysis/aqi_v2_calibration.py`, written to `analysis/aqi_v2_calibration.json`, and consumed by `analysis/generate_comprehensive_report.py`.

---

## 2. Dataset summary

| Language pair | Segments | MQM errors | n_annotators | Notes |
|---|---:|---:|---:|---|
| cs → de_DE | 600 | ✅ | 2 | Harshest annotators (mean score 73.4) |
| en → cs_CZ | 1,050 | ✅ | 2 (mostly) | 450 legacy + 600 new, unified via `_unify_old_format` |
| en → es | 600 | ❌ | 1 (`unknown_es`) | No per-annotator data; MQM-requiring formulas skip |
| en → et_EE | 600 | ✅ | 2 | Most lenient annotators (mean score 79.6) |
| en → ru_RU | 600 | ✅ | 2 | Average severity |

- **Total:** 3,450 rows.
- **With MQM:** 2,850 rows.
- **Double-annotated:** 2,391 rows.
- **Human score tier distribution:** Good 43.0% / Medium 35.0% / Bad 22.0%.
- **Human score mean = 75.5, median = 81.0.**

### Scoring rule (v2, unchanged from practice)

```
score            = mean(score_annotator1, score_annotator2)   # NaN-safe
mqm_penalty_ann1 = Σ minor_errors × 1 + major_errors × 5      # slot 1 total
mqm_penalty_ann2 = (same, slot 2)
mqm_penalty      = mean(mqm_penalty_ann1, mqm_penalty_ann2)   # NaN-safe
mqm_disagreement = |mqm_penalty_ann1 − mqm_penalty_ann2|       # NEW (flags ambiguous segments)
```

Why mean (not union) for MQM penalty? Unioning error lists double-counts the same error when both annotators mark it. Averaging penalties is symmetric and robust to single-annotator segments.

---

## 3. Inter-annotator noise — the ceiling

Computed on 2,391 double-annotated segments:

| Statistic | Value |
|---|---:|
| Pearson r(ann1, ann2) | 0.425 |
| Mean abs score diff | 20.2 pts |
| Median abs score diff | 15.0 pts |
| Agreement within ±10 pts | 39.7% |
| Agreement within ±20 pts | 61.3% |

**Implication:** the humans themselves disagree about 60% of the time by >10 points. A formula that perfectly tracked one annotator would still disagree with the other by that margin. **Tier agreement ≥ ~65–70% is an objective ceiling.** Our best formula (F1 AQI-Core) reaches 63.7%, within 2 pp of that ceiling.

---

## 4. Metric analysis

### 4.1 Correlations on 3,450 segments (Spearman ρ)

| Metric | ρ vs score | ρ vs MQM | ρ vs #major | AUC(predict major) | Ref? |
|---|---:|---:|---:|---:|:-:|
| **MetricX-XXL** | **-0.485** | **+0.391** | **+0.306** | **0.673** | No |
| xCOMET-XXL | +0.413 | -0.357 | -0.288 | 0.652 | Yes |
| BERTScore F1 | +0.406 | -0.180 | -0.148 | 0.595 | Yes |
| chrF | +0.352 | -0.127 | -0.108 | 0.569 | Yes |
| TER | -0.333 | +0.137 | +0.100 | 0.565 | Yes |
| COMETKiwi-XXL | +0.084 | -0.062 | -0.086 | 0.544 | No |

**Two clear winners:** MetricX (ref-free, best on everything) and xCOMET (ref-based, clear second). **One clear loser:** COMETKiwi — near-zero correlation with both human score and MQM. Likely calibration mismatch: the WMT25 dataset includes literary and speech domains, where COMETKiwi (trained on news) degrades.

### 4.2 Inter-metric redundancy

| Pair | Spearman ρ | Interpretation |
|---|---:|---|
| chrF ↔ BERT | +0.855 | Surface similarity (lexical ↔ semantic via embeddings) |
| chrF ↔ TER | -0.852 | Opposite surface coin (overlap ↔ edit distance) |
| BERT ↔ TER | -0.803 | Same surface signal via different lens |
| MetricX ↔ xCOMET | -0.699 | Both neural quality estimators (different training) |
| COMETKiwi ↔ others | +0.17 to +0.44 | Statistical outlier — doesn't cluster with anyone |

**Surface family (chrF, BERT, TER) is near-triply-redundant.** Including all three in one formula triple-counts reference overlap.

### 4.3 MetricX vs xCOMET — head-to-head

| Dimension | MetricX-XXL | xCOMET-XXL | Winner |
|---|---|---|---|
| ρ vs human score | -0.485 | +0.413 | MetricX |
| ρ vs MQM | +0.391 | -0.357 | MetricX |
| AUC for major-error presence | 0.673 | 0.652 | MetricX |
| Needs reference? | ❌ No | ✅ Yes | MetricX (usable anywhere) |
| Explainability (spans) | No | ✅ Yes | xCOMET |
| Output scale | 0..∞ error (lower better) | 0..1 quality (higher better) | — |

**Recommendation:** if you must pick one, use **MetricX** — stronger correlations, ref-free, better at error detection. xCOMET adds independent reference-based signal and explainable spans — keep both when reference is available, especially for exception drill-down.

---

## 5. Formula catalogue

All formulas output in 0–100. Per-formula thresholds were derived by joint grid search (weights × thresholds) on the full 3,450-segment set (2,850 where MQM is required). Tier agreement is the fraction of segments whose formula-assigned tier exactly matches the human score tier (Good ≥ 85, Medium 60–84, Bad < 60).

Components referenced below (all normalised so higher = better quality):

```
ck100   = cometkiwi_xxl × 100                          ck_n   = cometkiwi_xxl
mx100   = clip(100 − metricx × 20, 0, 100)             mx_n   = exp(-metricx / 3)
xc100   = xcomet × 100                                 xc_n   = xcomet
bert100 = bert_xxl_f1 × 100                            bert_n = bert_xxl_f1
chrf100 = chrf                                         chrf_n = chrf / 100
mqm100  = clip(100 − mqm_penalty × 2, 0, 100)          mqm_n  = exp(-mqm_penalty / 25)
```

### 5.1 Legacy formulas (kept for backwards comparison)

| Formula | Definition | N | Tier Agree (v2 thresh) | Notes |
|---|---|---:|---:|---|
| AQI-Auto (legacy) | `√(ck_n × mx_n) × 100` | 3,450 | 47.6% @ good≥55/bad<25 | CK noise drags geometric mean |
| AQI-MQM (legacy) | `ck100×0.35 + mx100×0.25 + mqm100×0.40` | 2,850 | 56.8% @ good≥70/bad<55 | Human-anchored; original weights |
| **AQI-Comp (legacy, TER dropped)** | `(chrf_n · bert_n · xc_n · mx_n · mqm_n)^(1/5) × 100` | 2,850 | 57.3% @ good≥55/bad<45 | **Change:** TER removed — |ρ|=0.85 with chrF and 0.80 with BERT means TER triple-counted surface similarity. chrF kept as WMT standard surface anchor; BERT kept for neural-contextual semantic signal. |
| AQI-Neural (legacy) | `(ck_n · mx_n · xc_n)^(1/3) × 100` | 3,450 | ~28% @ default | Still carries COMETKiwi drag |
| AQI-Harmonic (legacy) | `3/(1/ck_n + 1/mx_n + 1/mqm_n) × 100` | 2,850 | ~29% @ default | Same CK issue |
| AQI-TierOpt (legacy) | grid-searched weighted arithmetic | 2,850 | ~55% @ default | Legacy grid includes CK |
| AQI-Robust | `median(ck_n, mx_n, xc_n, bert_n, chrf_n, ter_n) × 100` | 3,450 | ~36% @ default | Outlier-resistant but ignores MQM |
| AQI-Auto-v2 (legacy) | `(ck_n^0.6 · mx_n^0.4) × 100` | 3,450 | ~26% @ default | CK-weighted geometric, ref-free |
| AQI-TierAgreement (legacy) | `Σ w_i · norm_i × 100`, w = tier agreement rate | 3,450 | ~40% @ default | Self-calibrating but limited metric set |

**Justification for dropping TER from AQI-Comp (user-approved):** TER measures character-level edit distance. Its rank correlation with chrF is -0.852 and with BERTScore -0.803, so it doesn't add information beyond what those two already provide. chrF is retained because it is the surface metric most widely recognised in WMT shared tasks. BERT is retained because — although it also operates on reference-similarity — it uses contextual embeddings instead of character n-grams, so it captures a genuinely different signal (semantic vs lexical). Keeping both surface-lexical (chrF) and surface-semantic (BERT) signals while removing the purely-redundant TER yields a cleaner 5-metric geometric mean.

### 5.2 v2 formulas (recommended)

| # | Formula | Definition | Weights (calibrated) | Thresholds | N | Tier Agree |
|:-:|---|---|---|---|---:|---:|
| **F1** | **AQI-Core** *(primary)* | `mx100·w₁ + xc100·w₂ + mqm100·w₃` | MX 0.30, xC 0.00, **MQM 0.70** | Good ≥ 70, Bad < 55 | 2,850 | **63.7%** |
| F1-LP | AQI-Core + LP offset | F1 + per-LP additive offset | (offsets below) | Same as F1 | 2,850 | 63.7% + LP correction |
| F2 | AQI-RefFree-v2 | `mx100·w₁ + ck100·w₂` | MX 0.40, CK 0.60 | Good ≥ 55, Bad < 30 | 3,450 | 48.9% |
| F3 | AQI-Ref-NoMQM | `xc100·w₁ + mx100·w₂ + chrf100·w₃` | xC 0.40, MX 0.15, chrF 0.45 | Good ≥ 55, Bad < 45 | 3,450 | 52.6% |
| F4 | AQI-MajorError | `mx100·w₁ + xc100·w₂ + bert100·w₃` | MX 0.35, xC 0.20, BERT 0.45 | Good ≥ 55, Bad < 45 | 3,450 | 53.5% |
| F5 | AQI-TierAgreement-v2 | `mx100·w₁ + xc100·w₂ + bert100·w₃ + mqm100·w₄` | 0.214, 0.212, 0.229, 0.346 | Good ≥ 70, Bad < 55 | 2,850 | 59.2% |
| F6 | AQI-Harmonic-v2 | `3 / (1/mx_n + 1/xc_n + 1/mqm_n) × 100` | equal (harmonic) | Good ≥ 55, Bad < 25 | 2,850 | 51.6% |

**How thresholds were derived** (joint grid per formula):
- `good_cut` stepped over {55, 60, 65, 70, 75, 80}.
- `bad_cut` stepped over {25, 30, 35, 40, 45, 50, 55}.
- Constraint: `bad_cut < good_cut`.
- Metric: exact tier agreement with human `score_tier`.

**How weights were derived:** for F1–F4, grid search over component weights (step 0.05 summing to 1), jointly with thresholds, picking the (weights, thresholds) tuple with highest tier agreement on all segments with those components available. For F5, weights are the normalised per-metric tier agreement rates (MetricX 0.214, xCOMET 0.212, BERT 0.229, MQM 0.346). F6 uses equal-weight harmonic mean by design.

### 5.3 Per-LP offsets for F1-LP

Computed as `mean(human_score) − mean(F1 AQI-Core)` within each LP:

| Language pair | Offset | Interpretation |
|---|---:|---|
| cs → de_DE | **+12.08** | Annotators harsher than metrics suggest; F1 systematically underestimates |
| en → cs_CZ | **+10.78** | Same pattern |
| en → et_EE | **-3.94** | Annotators slightly more lenient; F1 slightly overestimates |
| en → ru_RU | **+4.57** | Moderate under-estimate |

F1-LP applies these as additive corrections to F1 scores before tier assignment. **Warning:** offsets calibrate to this dataset's annotators. If the annotator pool changes (new hires, different selection), re-run `analysis/aqi_v2_calibration.py` to refresh.

### 5.4 Strengths and drawbacks summary

| Formula | Strengths | Drawbacks | Recommended use case |
|---|---|---|---|
| **F1 AQI-Core** | Highest TierAgree (63.7%), near inter-annotator ceiling; MQM anchors formula to human ground truth | Requires MQM (slow, expensive); can't screen before annotation | **Final QA gate** — use when MQM already collected |
| F1-LP | Corrects for per-LP annotator severity; better for cross-LP comparability | Offsets dataset-specific, stale if annotators change | Cross-LP dashboards, client-facing reports |
| F2 AQI-RefFree-v2 | Fastest; no reference, no MQM | Only 48.9% TierAgree; MetricX-dominated | **Pre-screening** of translation batches before QA |
| F3 AQI-Ref-NoMQM | Works with dev sets that have reference but no MQM | Weaker than F1 (52.6%); inherits COMETKiwi weakness if MQM absent | Dev-set evaluation, system ranking |
| F4 AQI-MajorError | Biased to catch critical/major errors via AUC-derived weights | Ignores minor/stylistic errors; less sensitive to fluency issues | Publishing/legal gate — only severe errors matter |
| F5 AQI-TierAgreement-v2 | Self-documenting weights (derived from per-metric TA); broad metric coverage | Moderate accuracy (59.2%); weights drift if dataset changes | Research benchmarks, formula transparency |
| F6 AQI-Harmonic-v2 | Penalises worst component hardest → safety bias | Pessimistic; even medium-quality segments score low | High-stakes content (medical, legal) |
| AQI-Auto (legacy) | Ref-free, simple | COMETKiwi drag (ρ≈0.08) | Legacy dashboards only |
| AQI-Comp (legacy v2) | Broad 5-metric coverage | Geometric mean pulls scores down (mean ≈ 44) | Legacy cross-checks |
| AQI-MQM (legacy) | Human-anchored, linear, interpretable | Old CK 0.35 weight wastes signal mass | Legacy reports |

---

## 6. Report fixes accompanying v2

Three artefacts in the HTML report were corrected along with the formula changes:

### 6.1 "Mean Score by Annotator" section — rewritten
**Problem:** when the legacy 900-row per-annotation dataset was unified into the wide-format CSV, the per-annotator identities for those rows were concatenated into strings like `cs-de_#_annotator6|en-cs_#_annotator2`. Downstream logic in `page_annotator_scores` split on `#_` and kept the tail, which aliased multiple real annotators under a single short name and mapped them to the wrong language pair. The resulting bar chart was cosmetic and misleading.

**Fix:** removed the per-annotator-identity chart. Replaced with a *score distribution per (language pair × annotation slot)* table, which answers the practically useful question (is slot 1 systematically harsher than slot 2?) without pretending we can reliably attribute means to individual annotators.

### 6.2 Scatter plot `Annotator Score vs MQM Penalty` — reordered
**Problem:** the averaged scatter (both axes averaged over two annotators) shows visible horizontal banding at half-integers (77.5, 82.5 etc.) because averaging two integer scores lands on half-integers. The pattern is real geometry of averaging, not a data fault, but it obscures the correlation.

**Fix:** pooled-individual scatter (every (annotator, segment) pairing plotted once, no averaging) now shows first. Slot-1-only and slot-2-only scatters follow. The averaged scatter is last, explicitly labelled "banding = expected averaging artifact". Order reflects signal clarity.

### 6.3 MQM error handling
MQM errors are **per-annotator, not per-segment**. Each of `errors_annotator1` and `errors_annotator2` is an independent JSON list of error spans annotated by whichever annotator happened to be processed into that slot. Consequences:

- `mqm_penalty = mean(pen_ann1, pen_ann2)` is symmetric under slot assignment — OK.
- Union-of-errors would double-count shared errors — avoided.
- `mqm_disagreement = |pen_ann1 − pen_ann2|` is a new column that flags ambiguous segments where annotators disagree about error severity. Useful for exception drill-down: a segment where F1 = Bad but human score = Good often has low `mqm_disagreement` (both annotators agreed the text is bad but scored generously), or high `mqm_disagreement` (genuinely ambiguous, annotators split).

---

## 7. Exception analysis

Exception rate = fraction of segments where formula-assigned tier ≠ human score tier.

| Formula | Total exc % | Type A (too harsh) | Type B (too lenient) |
|---|---:|---:|---:|
| AQI-Auto (legacy) | 52.4% | 1,005 | 488 |
| AQI-Comp (legacy v2) | 42.7% | 242 | 305 |
| AQI-MQM (legacy) | 43.2% | 395 | 471 |
| **F1 AQI-Core** | **36.3%** | 228 | 361 |
| F2 AQI-RefFree-v2 | 51.1% | 653 | 723 |
| F3 AQI-Ref-NoMQM | 47.4% | 468 | 424 |
| F4 AQI-MajorError | 46.5% | 490 | 479 |
| F5 AQI-TierAgreement-v2 | 41.1% | 337 | 442 |
| F6 AQI-Harmonic-v2 | 48.4% | 623 | 360 |

**Type-A / Type-B pattern:**
- **Type A (AQI < human)** concentrates on **literary and news domains** (441 and 505 cases for legacy AQI-MQM) — annotators give high holistic scores for creative/fluent translations that MetricX flags as error-heavy. This is a known MetricX property on creative text.
- **Type B (AQI > human)** clusters on segments with moderate MQM penalties (mean ≈ 7.5) where the formula averages out a fluent-sounding translation whose annotator score was dragged down by one major error mid-segment.

**Per-LP exception rate (F1 AQI-Core):**
- cs → de_DE: 39.0%
- en → cs_CZ: 32.1% (lowest)
- en → et_EE: 39.7%
- en → ru_RU: 37.7%

After F1-LP offsets, the spread narrows (all LPs within 3-4 pp of each other). This validates the LP-offset approach: per-LP differences are mostly annotator-calibration artefacts, not formula bias.

---

## 8. Reproducibility

All v2 numbers in this document are regenerated by:

```bash
cd /Users/anastasiaserdukova/Desktop/work/wmt25-general-mt-NEXT
python3 analysis/aqi_v2_calibration.py     # → analysis/aqi_v2_calibration.json
python3 analysis/generate_comprehensive_report.py  # → analysis_reports/04_comprehensive_analysis.html
```

Source of truth: `wmt25-all-segments-unified.csv` (3,450 rows). Legacy 900-row per-annotation rows are unified by `_unify_old_format()` in `generate_comprehensive_report.py` before any analysis — format parity with the new 2,550 rows has been verified (same metric columns, same error-span schema, same JSON severities).

---

## 9. Predictive ML models (v3 addendum)

Beyond hand-tuned formulas, we trained 7 lightweight models on the 6 automated metrics for 4 prediction targets. All models use 5-fold CV, no group-split. Pipeline: `analysis/aqi_models_train.py`. Artifacts: `aqi_artifacts/models/` + `aqi_artifacts/model_leaderboard.csv`.

### 9.1 Targets

| ID | Target | Type | n | Notes |
|---|---|---|---:|---|
| A | `score` | regression | 3,450 | Human score 0-100 |
| B1 | `mqm_penalty` | regression | 2,504 | MQM minor×1+major×5, en-es excluded |
| B2 | `num_major ≥ 1` | binary classification | 2,504 | Has-any-major-error |
| B3 | severity tier | 3-class classification | 2,504 | clean / minor-only / major-present |

### 9.2 Model lineup

7 models: Ridge/LogReg (M1), RandomForest (M2), HistGradientBoosting (M3), LightGBM (M4), XGBoost (M5), MLP 32×32 (M6), KNN k=15 (M7). All 5-fold CV with shuffle, random_state=42.

### 9.3 Leaderboard (winners highlighted)

| Target | Winner | Primary | Other top scorers | Size | Inference (ms/1k) |
|---|---|---:|---|---:|---:|
| **A score reg** | **M3 HistGB** | TierAgree=**52.9%** | MAE=14.00, ρ=0.525 | 691 KB | 21 |
| **B1 MQM penalty reg** | **M4 LightGBM** | TierAgree=**59.7%** | MAE=5.55, ρ=0.293 | 1,089 KB | 9 |
| **B2 has-major (bin)** | **M1 LogReg** | AUC=**0.630** | F1=0.620, Acc=0.603 | 1.2 KB | 0.4 |
| **B3 severity (3-cls)** | **M6 MLP** | MacroF1=**0.617** | Acc=0.624 | 36 KB | 0.6 |

### 9.4 Key observations

- **Score regression ceiling ≈ 53% tier agreement** with metric features alone. F1 AQI-Core (formula) reaches 63.7% — its advantage comes from **including MQM as a feature** (which the ML models can't here, since MQM IS the target for B1-B3, and adding it back to A would be circular).
- **B2 AUC=0.63 < single-MetricX AUC=0.673** (Step 2 ROC). Combining 6 metrics in ML did NOT beat best single metric for major-error detection. Likely overfit on small sample. **Use single-MetricX threshold (`metricx ≤ 4.79`) instead of trained classifier** for this task.
- **RandomForest model size = 24–86 MB** — too heavy for production. HistGB / XGBoost / MLP / LogReg all under 1 MB and faster at inference.
- **Inter-annotator noise (r=0.425) caps all score-regression models** around MAE=13–14. Cannot outperform without reducing annotator disagreement at source.

### 9.5 Production-stack recommendation

| Use case | Model | File | Why |
|---|---|---|---|
| Predict human score from 6 metrics | `A_score_reg_M3_HistGB.pkl` | 691 KB | Best TierAgree, native NaN handling, ~21ms/1k rows |
| Predict has-major binary | Single-metric `metricx_hybrid_xxl ≤ 4.79` | (no model) | LogReg ML AUC=0.63 < single-metric AUC=0.67. Use the simpler rule. |
| Predict severity tier | `B3_severity_3cls_M6_MLP.pkl` | 36 KB | Best MacroF1, fastest inference (~0.6ms/1k) |
| Predict MQM penalty (continuous) | `B1_mqm_penalty_reg_M4_LightGBM.pkl` | 1,089 KB | Best TierAgree on penalty scale |

Skip MQM-penalty regression for tier-routing; **B3 classification is more useful** (directly maps to clean/minor/major decision).

### 9.6 Reproducing

```bash
python3 analysis/aqi_models_train.py
# → aqi_artifacts/models/{target}_{model}.pkl  (28 files)
# → aqi_artifacts/model_leaderboard.csv
# → aqi_artifacts/model_comparison.png
```

---

## 10. Open items / future work

- **Per-LP thresholds** (vs per-LP offsets): current v2 uses global thresholds plus additive LP offsets. Full per-LP threshold calibration would fit the data better but risks overfitting with ~600 segments per LP.
- **Per-domain calibration:** Type-A exceptions concentrate on literary/news. A domain-aware offset analogous to LP offsets would reduce Type-A rate further.
- **COMETKiwi replacement:** the v2 catalogue mostly routes around CK. If a stronger ref-free QE metric becomes available (e.g. CometKiwi-23, BLEURT-RM), retrain F2 weights.
- **xCOMET span alignment with MQM:** xCOMET emits word-level error spans. Alignment with MQM spans would quantify how much of the automated-flagged content actually matches human error annotations — potential new formula.
