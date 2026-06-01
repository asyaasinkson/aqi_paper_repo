# Project Briefing — AQI on WMT25 General MT

Briefing for an AI assistant that has zero prior context. Read top-to-bottom, then you can answer questions about the project.

---

## 1. What this project is

We are building **AQI (Alconost Quality Index)** — a single 0–100 score that predicts how a human editor would rate a machine translation, computed from cheap automatic metrics so we don't have to pay for human review on every segment.

The dataset we work on is the **WMT25 General Machine Translation Shared Task** human evaluation release:
- `data/wmt25-genmt.jsonl` — sources + system translations
- `data/wmt25-genmt-humeval.jsonl` — sources + translations + human annotations (scores 0–100 + MQM error spans with `minor`/`major` severity)
- `data/wmt25-genmt-humeval_control.jsonl` — control tasks all annotators saw (for reliability)

40 MT systems (Mistral-Medium, Gemma-3-27B, Claude-4, GemTrans, TowerPlus, DeepSeek-V3, GPT-4.1, Gemini-2.5-Pro, NLLB, Llama-4-Maverick, online engines, etc.). Each segment may have multiple annotators per system; scores are integers, error spans have `start_i`, `end_i`, `severity`.

The unified working CSV is `data/wmt25-all-segments-unified.csv` — 3,450 segment-system pairs across 5 language pairs.

---

## 2. Dataset summary

| LP | Segments | Has MQM | n_annotators | Notes |
|---|---:|---|---:|---|
| cs → de_DE | 600 | yes | 2 | Harshest annotators (mean 73.4) |
| en → cs_CZ | 1,050 | yes | 2 mostly | 450 legacy + 600 new, unified via `_unify_old_format` |
| en → es | 600 | **no** | 1 (`unknown_es`) | No per-annotator data; MQM-needing formulas skip |
| en → et_EE | 600 | yes | 2 | Most lenient (mean 79.6) |
| en → ru_RU | 600 | yes | 2 | Average severity |

- 3,450 rows total, 2,850 with MQM, 2,391 double-annotated.
- Human score tier split: Good 43% / Medium 35% / Bad 22% (Good ≥85, Medium 60–84, Bad <60).
- Score mean 75.5, median 81.

Scoring rule:
```
score        = mean(score_annotator1, score_annotator2)
mqm_penalty  = mean(pen_ann1, pen_ann2),  pen = Σ minor·1 + major·5
mqm_disagree = |pen_ann1 − pen_ann2|
```
Mean (not union) of MQM penalties — union double-counts shared errors.

---

## 3. The six automatic metrics we use

For every (source, translation, reference?) we precomputed:

| Metric | Type | Ref needed | Scale | Spearman ρ vs human score (3,450) |
|---|---|---|---|---:|
| **MetricX-XXL** | neural QE | no | 0..∞ error (lower=better) | **−0.485** (best) |
| xCOMET-XXL | neural QE | yes | 0..1 (higher=better) | +0.413 |
| BERTScore F1 | reference | yes | 0..1 | +0.406 |
| chrF | surface | yes | 0..100 | +0.352 |
| TER | edit distance | yes | lower=better | −0.333 |
| COMETKiwi-XXL | ref-free QE | no | 0..1 | **+0.084** (≈ noise) |

Key findings:
- **MetricX is the strongest single signal**, ref-free, also best AUC for major-error detection (0.673).
- **COMETKiwi is effectively dead** on this data (ρ ≈ 0.08) — likely calibration mismatch with WMT25 literary/speech domains.
- **chrF / BERT / TER triple-redundant** (pairwise |ρ| 0.80–0.85). TER was dropped from the comprehensive formula.

---

## 4. The inter-annotator ceiling

On 2,391 double-annotated segments:
- Pearson r(ann1, ann2) = **0.425**
- Mean |Δ| score = **20.2 pts**, median 15
- Agreement within ±10 pts: 39.7%, within ±20: 61.3%

**Implication: tier-agreement ceiling is ~65–70%.** A formula that perfectly tracks one annotator still disagrees ~60% with the other beyond 10 points. Our best formula (F1 AQI-Core) hits **63.7%** tier agreement — within 2 pp of that ceiling, so further gains are bounded by annotator noise itself, not by formula sophistication.

---

## 5. Formula catalog (v2)

Components, normalised so higher = better:
```
ck100   = cometkiwi_xxl × 100         ck_n   = cometkiwi_xxl
mx100   = clip(100 − metricx·20, 0, 100)   mx_n = exp(-metricx/3)
xc100   = xcomet × 100                xc_n   = xcomet
bert100 = bert_xxl_f1 × 100           bert_n = bert_xxl_f1
chrf100 = chrf                        chrf_n = chrf/100
mqm100  = clip(100 − mqm_penalty·2, 0, 100)   mqm_n = exp(-mqm_penalty/25)
```

### Recommended v2 formulas

| # | Name | Definition | Weights | Thresh (Good/Bad) | N | TierAgree |
|:-:|---|---|---|---|---:|---:|
| **F1** | **AQI-Core** *(primary)* | `mx100·w₁ + xc100·w₂ + mqm100·w₃` | 0.30 / 0.00 / **0.70** | 70 / 55 | 2,850 | **63.7%** |
| F1-LP | AQI-Core + LP offset | F1 + per-LP additive | (offsets below) | same | 2,850 | 63.7% + cross-LP correction |
| F2 | AQI-RefFree-v2 | `mx100·w₁ + ck100·w₂` | 0.40 / 0.60 | 55 / 30 | 3,450 | 48.9% |
| F3 | AQI-Ref-NoMQM | `xc100 + mx100 + chrf100` | 0.40 / 0.15 / 0.45 | 55 / 45 | 3,450 | 52.6% |
| F4 | AQI-MajorError | `mx100 + xc100 + bert100` | 0.35 / 0.20 / 0.45 | 55 / 45 | 3,450 | 53.5% |
| F5 | AQI-TierAgreement-v2 | mx + xc + bert + mqm | 0.214 / 0.212 / 0.229 / 0.346 | 70 / 55 | 2,850 | 59.2% |
| F6 | AQI-Harmonic-v2 | `3 / (1/mx_n + 1/xc_n + 1/mqm_n) ·100` | equal | 55 / 25 | 2,850 | 51.6% |

Weights & thresholds derived by joint grid search (weights step 0.05, summing to 1; `good_cut` ∈ {55..80}, `bad_cut` ∈ {25..55}, `bad < good`), maximising exact tier agreement vs human score tier. F5 weights = normalised per-metric tier-agreement rates.

### Per-LP offsets for F1-LP (mean human − mean F1 per LP)

| LP | Offset | Reading |
|---|---:|---|
| cs → de_DE | +12.08 | Harsh annotators; F1 underestimates |
| en → cs_CZ | +10.78 | Same |
| en → et_EE | −3.94 | Lenient; F1 slightly over |
| en → ru_RU | +4.57 | Moderate under |

Offsets are dataset-specific; rerun calibration if annotator pool changes.

### Legacy formulas (kept for back-compat)
AQI-Auto, AQI-MQM, AQI-Comp, AQI-Neural, AQI-Harmonic, AQI-TierOpt, AQI-Robust, AQI-Auto-v2, AQI-TierAgreement. All inferior to F1 on TierAgree; mostly used for comparison tables.

### Strengths & use cases

| Formula | Best for |
|---|---|
| **F1 AQI-Core** | Final QA gate when MQM already collected |
| F1-LP | Cross-LP dashboards / client reports |
| F2 | Pre-screening before any QA (no ref, no MQM, fastest) |
| F3 | Dev-set evaluation (ref but no MQM) |
| F4 | Publishing/legal gate — only severe errors matter |
| F5 | Research benchmarks / transparent weights |
| F6 | High-stakes content (penalises worst component) |

---

## 6. Per-LP linear formulas

Each LP also has its own ridge / lasso / elasticnet fit (independent coefficients) — same shape:
```
AQI_residual = intercept + Σ coef_i · z(x_i) + LP_offset(lp)
```
Per-LP intercepts replace the global +70.0335: cs→de +79.12, en→cs +76.85, en→et +54.76, en→ru +75.29. Coefficient **signs can flip across LPs** (e.g. `bert_xxl_f1` − on cs→de but + on en→et) — expected given LP-specific noise.

Test ρ ranges 0.35 (en→ru) to 0.57 (en→et). Source JSONs: `aqi_artifacts/formulas_per_lp/`.

---

## 7. Predictive ML models (v3 addendum)

Beyond hand-tuned formulas, 7 lightweight models trained on the 6 metric features, 5-fold CV, seed 42. Pipeline: `analysis/aqi_models_train.py`. Artifacts: `aqi_artifacts/models/` + `aqi_artifacts/model_leaderboard.csv`.

### Targets

| ID | Target | Task | n |
|---|---|---|---:|
| A | `score` | regression | 3,450 |
| B1 | `mqm_penalty` | regression | 2,504 |
| B2 | `num_major ≥ 1` | binary | 2,504 |
| B3 | severity tier (clean / minor / major) | 3-class | 2,504 |

### Model lineup
M1 Ridge/LogReg, M2 RandomForest, M3 HistGradientBoosting, M4 LightGBM, M5 XGBoost, M6 MLP 32×32, M7 KNN k=15.

### Winners

| Target | Winner | Headline | Size | Inf (ms/1k) |
|---|---|---|---:|---:|
| A score reg | **M3 HistGB** | TierAgree **52.9%**, MAE 14.00, ρ 0.525 | 691 KB | 21 |
| B1 MQM-penalty reg | **M4 LightGBM** | TierAgree **59.7%**, MAE 5.55, ρ 0.293 | 1,089 KB | 9 |
| B2 has-major (bin) | **M1 LogReg** | AUC **0.630** | 1.2 KB | 0.4 |
| B3 severity (3-cls) | **M6 MLP** | MacroF1 **0.617** | 36 KB | 0.6 |

### Key findings
- ML score-regression ceiling ≈ **53% tier agreement** with metric features alone — F1 formula beats it (63.7%) only because F1 includes MQM directly, which is *circular* if MQM is the target.
- For has-major detection, **single-MetricX threshold (`metricx_hybrid_xxl ≤ 4.79`)** has AUC 0.673 vs LogReg ML 0.630. **Use the simple rule, not the trained classifier** — fewer params, better signal.
- RandomForest model files 24–86 MB → too heavy for prod. HistGB / XGBoost / MLP / LogReg all <1 MB.
- Inter-annotator noise (r=0.425) caps all score-regression MAE around 13–14. No model architecture fixes this without reducing source disagreement.

### Production stack we recommend

| Job | Choice |
|---|---|
| Predict human score | `A_score_reg_M3_HistGB.pkl` |
| Predict has-major | rule `metricx_hybrid_xxl ≤ 4.79` (not ML) |
| Predict severity tier | `B3_severity_3cls_M6_MLP.pkl` |
| Predict MQM penalty | `B1_mqm_penalty_reg_M4_LightGBM.pkl` |

Plus two operational quality gates from ROC analysis:
- **Auto-approve:** `xCOMET ≥ 0.672` (AUC 0.710)
- **Flag for review:** `MetricX > 4.656` (AUC 0.742)

---

## 8. Test-set evaluation (900-segment holdout)

Stratified 15% holdout, seed 42, n=900 (cs→de 200, en→cs 200, en→et 200, en→ru 300). Score mean 73.76, has_major 28.9%. Train = full 3,450 (B-targets augmented with synth → 6,132).

Top 10 predictors (Spearman ρ vs human score, test set):

| Rank | Predictor | ρ |
|---:|---|---:|
| 1 | F1 AQI-Core (uses MQM) | 0.668 |
| 2 | F1 AQI-Core + LP | 0.667 |
| 3 | F5 AQI-TierAgree-v2 | 0.623 |
| 4 | AQI-Comp legacy v2 | 0.608 |
| 5 | AQI-MQM legacy | 0.587 |
| 6 | AQI-Harmonic legacy | 0.570 |
| 7 | F6 AQI-Harmonic-v2 | 0.568 |
| 8 | AQI-Neural legacy | 0.541 |
| 9 | M6 MLP score regression | 0.539 |
| 10 | M1 LogReg B2 | 0.536 |

F1 with MQM remains top. Among no-MQM predictors the ceiling is ~0.54.

---

## 9. Exception analysis

Exception = formula tier ≠ human tier.

| Formula | Total exc % | Type A (too harsh) | Type B (too lenient) |
|---|---:|---:|---:|
| AQI-Auto legacy | 52.4% | 1,005 | 488 |
| AQI-MQM legacy | 43.2% | 395 | 471 |
| **F1 AQI-Core** | **36.3%** | 228 | 361 |
| F2 RefFree-v2 | 51.1% | 653 | 723 |
| F6 Harmonic-v2 | 48.4% | 623 | 360 |

- **Type A** clusters on **literary / news** — fluent creative translations that MetricX flags as error-heavy. Known MetricX property on creative text.
- **Type B** clusters on segments with moderate MQM (~7.5 penalty) where one mid-segment major error tanks the human score but the formula averages it out.
- After F1-LP offsets, per-LP exception rates narrow to within 3–4 pp → confirms per-LP gaps are mostly annotator-calibration, not formula bias.

---

## 10. Report fixes we shipped with v2

1. **"Mean Score by Annotator" chart removed.** Legacy 900-row rows had pipe-joined annotator IDs (`cs-de_#_ann6|en-cs_#_ann2`). Splitting on `#_` aliased annotators across LPs and produced a misleading bar chart. Replaced with score distribution per (LP × slot) — answers the real question (is slot 1 systematically harsher?) without fake attribution.
2. **Scatter ordering: pooled-individual first.** The averaged (annotator1+annotator2)/2 scatter shows horizontal banding at half-integers (real averaging geometry, not a bug). We now show pooled-individual scatter first, slot-1 and slot-2 second, averaged last with an explicit label.
3. **MQM = per-annotator, not per-segment.** `mqm_penalty = mean(pen_ann1, pen_ann2)` is symmetric under slot swap. Union would double-count. Added `mqm_disagreement = |pen1 − pen2|` to flag ambiguous segments for drill-down.

---

## 11. Reproducibility

```bash
cd /Users/anastasiaserdukova/Desktop/work/wmt25-general-mt-NEXT
python3 analysis/aqi_v2_calibration.py             # → analysis/aqi_v2_calibration.json
python3 analysis/generate_comprehensive_report.py   # → analysis_reports/04_comprehensive_analysis.html
python3 analysis/aqi_models_train.py                # → aqi_artifacts/models/, model_leaderboard.csv
```

Source-of-truth CSV: `wmt25-all-segments-unified.csv` (3,450 rows). Legacy 900 rows unified via `_unify_old_format()` before any analysis.

Key file map:
- `data/` — source jsonl + unified CSV
- `analysis/` — calibration, report-gen, model-training scripts
- `aqi_artifacts/` — fitted models, formula JSONs (`formulas/`, `formulas_per_lp/`), leaderboards, plots
- `analysis_reports/` — generated HTML dashboards (`04_comprehensive_analysis.html` is the main one)
- `final_reports/` — published reports (English + Russian)
- `AQI_DOCS/` — sectioned HTML methodology (problem → data → metrics → ceiling → formulas → ML → exceptions → conclusion)
- `AQI_METHODOLOGY_v2.md` — canonical methodology doc (supersedes v1)
- `MODELS_METRICS_ONLY.md`, `MODELS_FULL_DATA.md`, `AQI_FORMULAS_PER_LP.md` — detailed formula / model references
- `AQI_Update_RU.md`, `Weekly_AQI_Research_Report.md` — narrative status updates

---

## 12. Open questions / future work

- **Per-LP thresholds** (instead of just per-LP offsets) — fits data better but risks overfit with ~600 seg/LP.
- **Per-domain offsets** — Type-A exceptions concentrate on literary/news; domain-aware correction could shrink Type-A.
- **COMETKiwi replacement** — current v2 routes around it. If CometKiwi-23 / BLEURT-RM shows stronger ρ, retrain F2.
- **xCOMET span alignment with MQM spans** — quantify overlap between auto-flagged and human-flagged error regions → potential new formula.
- **Holdout generalisation test** — run final stack on 500–1000 fresh segments outside WMT25 to check for dataset-specific overfit.

---

## 13. One-paragraph elevator

We took WMT25's 3,450 human-annotated MT segments across 5 language pairs, evaluated 6 automatic quality metrics, and found MetricX dominant + COMETKiwi near-useless on this data. We calibrated a family of formulas (F1–F6) and trained 7 ML models on 4 targets. **F1 AQI-Core** (MetricX + xCOMET + MQM, weights 0.30/0.00/0.70) reaches **63.7% tier agreement** vs the **~65–70% ceiling** set by inter-annotator noise. ML on metric features alone caps at 53% (no MQM as input). For ops we recommend F1 as the final-QA gate, an `xCOMET ≥ 0.672` auto-approve gate, and a `MetricX > 4.656` review flag — bypassing the trained binary classifier which underperforms the single metric.
