# Data

## Shipped in this repo

### `wmt25-all-segments-unified.csv` — the canonical AQI corpus

The single CSV all experiments rely on. Long format: one row per
segment × system × annotation. **3,450 unique segment–system records** across
5 language pairs (cs→de, en→cs, en→es, en→et, en→ru) and 40 MT systems.

Key columns:

| Column | Meaning |
|---|---|
| `doc_id`, `src_lang`, `tgt_lang`, `domain`, `system` | segment identity |
| `src_text`, `ref_text`, `sys_text` | source, reference, hypothesis |
| `score`, `n_annotators`, `n_annotations`, `annotator` | human holistic score (0–100) + provenance |
| `score_annotator1/2`, `errors_annotator1/2` | per-annotator score + MQM error spans (double-annotated subset) |
| `bert_xxl_f1`, `chrf`, `cometkiwi_xxl`, `metricx_hybrid_xxl`, `ter`, `xcomet` | the six automatic metrics |

Caveat (see paper §2.1): the en→es segments (n = 600) come from an earlier WMT
release under a different annotation protocol (multi-annotator averaging, no
individual annotator ids, no MQM) and are excluded from inter-annotator
statistics.

### `600_merged_test.csv` — held-out test set (with metrics)

The independent 600-segment test batch (583 usable after NaN filtering), already
joined with the six automatic metrics. Used for the final comparison in paper §3
(`aqi_closed_form_report.py`, `aqi_final_comparison.py`, `aqi_model_formulas_report.py`,
`aqi_neural_models_report.py`, `aqi_overall_winner_report.py`, `aqi_experiments_report.py`).

### `batch_1000segs_merged.csv` — extended held-out evaluation set

A ~1,470-row evaluation batch with the six metrics plus per-annotator scores,
used as the held-out test by `aqi_test_evaluation.py`, `aqi_formula_trainer.py`,
and the neural `is_test` mask in `aqi_neural_precompute_v3.py` / `aqi_neural_train_v3.py`.

## Raw WMT25 data — NOT shipped (public release)

The raw system outputs and full human evaluation are the public WMT25 General-MT
release and are not stored here. Fetch from the official repo:

```bash
# Sources + all system translations
wget https://github.com/wmt-conference/wmt25-general-mt/raw/refs/heads/main/data/wmt25-genmt.jsonl

# Sources + system translations + human annotations
wget https://github.com/wmt-conference/wmt25-general-mt/raw/refs/heads/main/data/wmt25-genmt-humeval.jsonl
```

Task page: https://www2.statmt.org/wmt25/

The `humeval/` pipeline at repo root documents how the raw human-evaluation
JSONL was ingested, clustered, and merged with automatic metric scores to
produce `wmt25-all-segments-unified.csv`.
