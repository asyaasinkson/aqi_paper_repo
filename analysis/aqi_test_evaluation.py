#!/usr/bin/env python3
"""
Evaluate every AQI predictor on held-out test set batch_1000segs_merged.csv (n=900).

Predictors:
  • 28 trained ML models (4 targets × 7 models). Each B-target output is
    converted to a final 0-100 quality index (so every predictor is
    directly comparable to the human score scale).
  • 14 AQI formulas (legacy + v2). Already on 0-100 scale.

For every predictor we compute its correlation/error against three
"ground truth" signals — human score, mqm_penalty, num_major — even
though the production pipeline only knows about the 6 metric features.
The mqm/major correlations are validation-only; the production target
is the human score.

Outputs:
  aqi_artifacts/test_eval_models.csv        — per-model metrics
  aqi_artifacts/test_eval_formulas.csv      — per-formula metrics
  aqi_artifacts/test_eval_correlations.csv  — predictor × {score,mqm,num_major}
  aqi_artifacts/test_eval_edge_cases.csv    — extreme rows
  aqi_artifacts/test_eval_predictions.csv   — full row-level predictions
  aqi_artifacts/test_eval_results.json      — structured numbers
  aqi_artifacts/test_corr_heatmap.png       — predictor correlations grid
  aqi_artifacts/test_corr_bars.png          — top predictors bar chart
  aqi_artifacts/test_score_scatter.png      — best-of-each scatter plot
  aqi_artifacts/test_confusion_matrices.png
  aqi_artifacts/test_calibration_plots.png
"""

import json
import os
import pickle
import warnings
from glob import glob

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                              mean_absolute_error, precision_score,
                              recall_score, roc_auc_score, roc_curve)

warnings.filterwarnings('ignore')

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..'))
ART  = os.path.join(ROOT, 'aqi_artifacts')
MODELS_DIR = os.path.join(ART, 'models')
TEST_CSV = os.path.join(ROOT, 'data', 'batch_1000segs_merged.csv')

OUT_M    = os.path.join(ART, 'test_eval_models.csv')
OUT_F    = os.path.join(ART, 'test_eval_formulas.csv')
OUT_C    = os.path.join(ART, 'test_eval_correlations.csv')
OUT_EDGE = os.path.join(ART, 'test_eval_edge_cases.csv')
OUT_PRED = os.path.join(ART, 'test_eval_predictions.csv')
OUT_JSON = os.path.join(ART, 'test_eval_results.json')
OUT_CONF = os.path.join(ART, 'test_confusion_matrices.png')
OUT_CALI = os.path.join(ART, 'test_calibration_plots.png')
OUT_SCAT = os.path.join(ART, 'test_score_scatter.png')
OUT_HEAT = os.path.join(ART, 'test_corr_heatmap.png')
OUT_BARS = os.path.join(ART, 'test_corr_bars.png')

FEATURES = ['bert_xxl_f1', 'chrf', 'cometkiwi_xxl',
            'metricx_hybrid_xxl', 'ter', 'xcomet']

# ─── Load test set ────────────────────────────────────────────────────────────
print(f'[load] {TEST_CSV}')
df = pd.read_csv(TEST_CSV, low_memory=False)
print(f'  rows: {len(df)}')

def _pen(s):
    if pd.isna(s): return np.nan
    if str(s).strip() in ('[]', '', 'nan'): return 0.0
    try:
        es = json.loads(s)
        return sum(1 if e.get('severity') == 'minor'
                   else 5 if e.get('severity') == 'major'
                   else 0 for e in es)
    except Exception:
        return np.nan

def _major(s):
    if pd.isna(s): return np.nan
    if str(s).strip() in ('[]', '', 'nan'): return 0
    try:
        return sum(1 for e in json.loads(s) if e.get('severity') == 'major')
    except Exception:
        return np.nan

df['pen1'] = df['errors_annotator1'].apply(_pen)
df['pen2'] = df['errors_annotator2'].apply(_pen)
df['mqm_penalty'] = df[['pen1', 'pen2']].mean(axis=1, skipna=True)

df['maj1'] = df['errors_annotator1'].apply(_major)
df['maj2'] = df['errors_annotator2'].apply(_major)
df['num_major'] = df[['maj1', 'maj2']].mean(axis=1, skipna=True)

print(f'  MQM available: {df.mqm_penalty.notna().sum()}')

# Features
X = df[FEATURES].fillna(df[FEATURES].mean()).values
y_score = df['score'].values
y_mqm = df['mqm_penalty'].values
y_num_major = df['num_major'].values
y_has_major = (df['num_major'] >= 1).astype(int).values
y_severity_str = df['mqm_penalty'].apply(
    lambda v: np.nan if pd.isna(v)
    else 'clean' if v == 0
    else 'minor' if v <= 5
    else 'major').values


def tier_score(v, good=85, bad=60):
    if pd.isna(v): return None
    return 'good' if v >= good else ('medium' if v >= bad else 'bad')


# ─── Quality-index conversion functions ───────────────────────────────────────
# Every B-target prediction is mapped to a 0-100 quality scale so it can be
# compared to human score directly.
def quality_from_mqm_pred(mqm_pred):
    """Higher is better. mqm_penalty 0 → 100, mqm 50 → 0."""
    return np.clip(100 - mqm_pred * 2, 0, 100)


def quality_from_has_major_proba(proba):
    """Probability of major error. 0 → 100, 1 → 0."""
    return (1 - proba) * 100


def quality_from_severity_label(labels):
    """Map class labels to quality midpoints."""
    mapping = {'clean': 90.0, 'minor': 70.0, 'major': 40.0}
    return np.array([mapping.get(str(l), 50.0) for l in labels])


# ─── Evaluate trained models ──────────────────────────────────────────────────
print('\n[eval] trained models')
model_rows = []
predictions = pd.DataFrame({
    'doc_id': df['doc_id'], 'system': df['system'],
    'src_lang': df['src_lang'], 'tgt_lang': df['tgt_lang'],
    'score': df['score'], 'mqm_penalty': df['mqm_penalty'],
    'num_major': df['num_major'], 'has_major': y_has_major,
})

confusions = {}
calibrations = {}
quality_predictions = {}  # {predictor_name: 0-100 array}

for pkl_path in sorted(glob(os.path.join(MODELS_DIR, '*.pkl'))):
    name = os.path.basename(pkl_path).replace('.pkl', '')
    target_id = None
    model_name = None
    for tid in ['A_score_reg', 'B1_mqm_penalty_reg', 'B2_has_major_clf', 'B3_severity_3cls']:
        if name.startswith(tid + '_'):
            target_id = tid
            model_name = name[len(tid) + 1:]
            break
    if target_id is None:
        print(f'  skip {name}')
        continue

    with open(pkl_path, 'rb') as f:
        payload = pickle.load(f)
    model = payload['model']
    le = payload.get('label_encoder')
    kind = payload['target_kind']

    # Predict on full test set (impute features so every row gets a prediction)
    if kind == 'reg':
        y_pred = model.predict(X)
        if target_id == 'A_score_reg':
            quality = np.clip(y_pred, 0, 100)
            mae = float(mean_absolute_error(y_score, y_pred))
            rmse = float(np.sqrt(((y_score - y_pred) ** 2).mean()))
            rho, _ = stats.spearmanr(y_score, y_pred)
            yt_t = pd.Series(y_score).apply(lambda v: tier_score(v, 85, 60))
            yp_t = pd.Series(y_pred).apply(lambda v: tier_score(v, 85, 60))
            ta = float((yt_t == yp_t).mean()) * 100
            row = {'target': target_id, 'model': model_name,
                   'MAE_vs_score': round(mae, 3), 'RMSE_vs_score': round(rmse, 3),
                   'rho_vs_score': round(float(rho), 3),
                   'TierAgree_pct': round(ta, 2)}
        else:  # B1
            quality = quality_from_mqm_pred(y_pred)
            valid = ~np.isnan(y_mqm)
            mae_m = float(mean_absolute_error(y_mqm[valid], y_pred[valid]))
            rho_m, _ = stats.spearmanr(y_mqm[valid], y_pred[valid])
            row = {'target': target_id, 'model': model_name,
                   'MAE_vs_mqm': round(mae_m, 3),
                   'rho_vs_mqm': round(float(rho_m), 3)}
        col_name = f'{target_id}__{model_name}'
        predictions[col_name + '_quality'] = quality
        quality_predictions[col_name] = quality

    elif kind == 'bin':  # B2
        proba = model.predict_proba(X)[:, 1]
        lbl = (proba >= 0.5).astype(int)
        quality = quality_from_has_major_proba(proba)
        valid = ~np.isnan(y_num_major)
        auc = float(roc_auc_score(y_has_major[valid], proba[valid]))
        acc = float(accuracy_score(y_has_major[valid], lbl[valid]))
        f1  = float(f1_score(y_has_major[valid], lbl[valid]))
        row = {'target': target_id, 'model': model_name,
               'AUC': round(auc, 3), 'Accuracy': round(acc, 3), 'F1': round(f1, 3)}
        cm = confusion_matrix(y_has_major[valid], lbl[valid])
        confusions[(target_id, model_name)] = (cm, ['no_major', 'has_major'])
        calibrations[(target_id, model_name)] = (y_has_major[valid], proba[valid])
        col_name = f'{target_id}__{model_name}'
        predictions[col_name + '_proba'] = proba
        predictions[col_name + '_quality'] = quality
        quality_predictions[col_name] = quality

    else:  # B3 mclf
        lbl_enc = model.predict(X)
        if le is not None:
            lbl = le.inverse_transform(lbl_enc)
        else:
            lbl = lbl_enc
        quality = quality_from_severity_label(lbl)
        valid_mask = ~pd.isna(pd.Series(y_severity_str))
        if le is not None:
            y_true_enc = le.transform(y_severity_str[valid_mask])
        else:
            y_true_enc = y_severity_str[valid_mask]
        acc = float(accuracy_score(y_true_enc, lbl_enc[valid_mask]))
        mf1 = float(f1_score(y_true_enc, lbl_enc[valid_mask], average='macro', zero_division=0))
        row = {'target': target_id, 'model': model_name,
               'Accuracy': round(acc, 3), 'MacroF1': round(mf1, 3)}
        cm = confusion_matrix(y_true_enc, lbl_enc[valid_mask])
        confusions[(target_id, model_name)] = (cm, le.classes_.tolist() if le else ['clean','major','minor'])
        col_name = f'{target_id}__{model_name}'
        predictions[col_name + '_label'] = lbl
        predictions[col_name + '_quality'] = quality
        quality_predictions[col_name] = quality

    print(f'  {target_id:<22} {model_name:<18} {row}')
    model_rows.append(row)

models_df = pd.DataFrame(model_rows)
models_df.to_csv(OUT_M, index=False)
print(f'\n✓ wrote {OUT_M}')

# ─── Evaluate AQI formulas ────────────────────────────────────────────────────
print('\n[eval] AQI formulas')
calib_path = os.path.join(HERE, 'aqi_v2_calibration.json')
with open(calib_path) as f:
    calib = json.load(f)

ck = df['cometkiwi_xxl'].values
mx_raw = df['metricx_hybrid_xxl'].values
xc = df['xcomet'].values
bert = df['bert_xxl_f1'].values
chrf = df['chrf'].values
ter = df['ter'].values
mqm = df['mqm_penalty'].values

ck_n = ck
mx_n = np.exp(-mx_raw / 3.0)
xc_n = xc
bert_n = bert
chrf_n = chrf / 100.0
ter_n = np.exp(-ter / 30.0)
mqm_n = np.exp(-mqm / 25.0)

ck100 = ck * 100
mx100 = np.clip(100 - mx_raw * 20, 0, None)
xc100 = xc * 100
bert100 = bert * 100
chrf100 = chrf
mqm100 = np.clip(100 - mqm * 2, 0, None)


def _w(name, default):
    s = calib.get('formulas', {}).get(name, {})
    return s.get('weights') or default

def _th(name, default):
    s = calib.get('formulas', {}).get(name, {})
    return tuple(s.get('thresholds') or default)


aqi = {}
# Legacy formulas (some use MQM, some don't — keep for benchmark)
aqi['AQI-Auto (legacy, no-MQM)']        = np.sqrt(ck_n * mx_n) * 100
aqi['AQI-Neural (legacy, no-MQM)']      = ((ck_n * mx_n * xc_n).clip(0)) ** (1/3) * 100
aqi['AQI-Robust (legacy, no-MQM)']      = np.median(np.column_stack([ck_n, mx_n, xc_n, bert_n, chrf_n, ter_n]), axis=1) * 100
aqi['AQI-Auto-v2 (legacy, no-MQM)']     = (ck_n ** 0.6 * mx_n ** 0.4) * 100
aqi['AQI-MQM (legacy, uses MQM)']       = ck100 * 0.35 + mx100 * 0.25 + mqm100 * 0.40
aqi['AQI-Comp (legacy v2 5m, uses MQM)']= ((chrf_n * bert_n * xc_n * mx_n * mqm_n).clip(0)) ** (1/5) * 100
aqi['AQI-Harmonic (legacy, uses MQM)']  = 3.0 / (1/np.clip(ck_n, 1e-6, None)
                                                  + 1/np.clip(mx_n, 1e-6, None)
                                                  + 1/np.clip(mqm_n, 1e-6, None)) * 100

# v2 formulas (uses-MQM kept for benchmark, no-MQM are production candidates)
w = _w('F1 AQI-Core', [0.30, 0.05, 0.65])
aqi['F1 AQI-Core (uses MQM)']           = mx100 * w[0] + xc100 * w[1] + mqm100 * w[2]

lp_offsets = calib.get('lp_offsets_f1_core', {})
def _offset(row):
    return lp_offsets.get(f"{row['src_lang']}->{row['tgt_lang']}", 0.0)
aqi['F1 AQI-Core + LP (uses MQM)']      = aqi['F1 AQI-Core (uses MQM)'] + df.apply(_offset, axis=1).values

w = _w('F2 AQI-RefFree-v2', [0.70, 0.30])
aqi['F2 AQI-RefFree-v2 (no-MQM, no-ref)'] = mx100 * w[0] + ck100 * w[1]

w = _w('F3 AQI-Ref-NoMQM', [0.60, 0.30, 0.10])
aqi['F3 AQI-Ref-NoMQM (no-MQM)']        = xc100 * w[0] + mx100 * w[1] + chrf100 * w[2]

w = _w('F4 AQI-MajorError', [0.45, 0.40, 0.15])
aqi['F4 AQI-MajorError (no-MQM)']       = mx100 * w[0] + xc100 * w[1] + bert100 * w[2]

w = _w('F5 AQI-TierAgreement', [0.214, 0.212, 0.229, 0.346])
aqi['F5 AQI-TierAgree-v2 (uses MQM)']   = mx100 * w[0] + xc100 * w[1] + bert100 * w[2] + mqm100 * w[3]

aqi['F6 AQI-Harmonic-v2 (uses MQM)']    = 3.0 / (1/np.clip(mx_n, 1e-6, None)
                                                  + 1/np.clip(xc_n, 1e-6, None)
                                                  + 1/np.clip(mqm_n, 1e-6, None)) * 100

# F7/F8 from new no-MQM grid (loaded if present)
if 'F7 AQI-NoMQM-Pro' in calib.get('formulas', {}):
    w = _w('F7 AQI-NoMQM-Pro', [0.4, 0.3, 0.3])
    aqi['F7 AQI-NoMQM-Pro (no-MQM)']    = mx100 * w[0] + xc100 * w[1] + bert100 * w[2]
if 'F8 AQI-RefFree-Pro' in calib.get('formulas', {}):
    w = _w('F8 AQI-RefFree-Pro', [0.5, 0.3, 0.2])
    aqi['F8 AQI-RefFree-Pro (no-MQM, no-ref)'] = mx100 * w[0] + ck100 * w[1] + ter_n * 100 * w[2]


human_tier = pd.Series(y_score).apply(lambda v: tier_score(v, 85, 60))

formula_thresh = {
    'AQI-Auto (legacy, no-MQM)':       (85, 60),
    'AQI-Neural (legacy, no-MQM)':     (85, 60),
    'AQI-Robust (legacy, no-MQM)':     (85, 60),
    'AQI-Auto-v2 (legacy, no-MQM)':    (85, 60),
    'AQI-MQM (legacy, uses MQM)':      (85, 60),
    'AQI-Comp (legacy v2 5m, uses MQM)':(85, 60),
    'AQI-Harmonic (legacy, uses MQM)': (85, 60),
    'F1 AQI-Core (uses MQM)':          _th('F1 AQI-Core', (70, 55)),
    'F1 AQI-Core + LP (uses MQM)':     _th('F1 AQI-Core', (70, 55)),
    'F2 AQI-RefFree-v2 (no-MQM, no-ref)': _th('F2 AQI-RefFree-v2', (60, 40)),
    'F3 AQI-Ref-NoMQM (no-MQM)':       _th('F3 AQI-Ref-NoMQM', (65, 45)),
    'F4 AQI-MajorError (no-MQM)':      _th('F4 AQI-MajorError', (65, 45)),
    'F5 AQI-TierAgree-v2 (uses MQM)':  _th('F5 AQI-TierAgreement', (70, 55)),
    'F6 AQI-Harmonic-v2 (uses MQM)':   _th('F6 AQI-Harmonic-v2', (55, 25)),
    'F7 AQI-NoMQM-Pro (no-MQM)':       _th('F7 AQI-NoMQM-Pro', (60, 40)),
    'F8 AQI-RefFree-Pro (no-MQM, no-ref)': _th('F8 AQI-RefFree-Pro', (60, 40)),
}

formula_rows = []
for fname, fvals in aqi.items():
    series = pd.Series(fvals)
    valid_idx = series.notna() & pd.Series(y_score).notna()
    n = int(valid_idx.sum())
    if n < 10:
        continue
    fv = series[valid_idx].values
    yv = y_score[valid_idx.values]
    rho, _ = stats.spearmanr(fv, yv)
    mae = float(mean_absolute_error(yv, fv))
    rmse = float(np.sqrt(((yv - fv) ** 2).mean()))
    g, b = formula_thresh.get(fname, (85, 60))
    f_tier = pd.Series(fv).apply(lambda v: tier_score(v, g, b))
    h_tier = pd.Series(yv).apply(lambda v: tier_score(v, 85, 60))
    ta = float((f_tier == h_tier).mean()) * 100
    formula_rows.append({
        'formula': fname, 'n': n,
        'mean': round(float(fv.mean()), 2),
        'std': round(float(fv.std()), 2),
        'min': round(float(fv.min()), 2),
        'max': round(float(fv.max()), 2),
        'rho_vs_score': round(float(rho), 3),
        'MAE_vs_score': round(mae, 2),
        'RMSE_vs_score': round(rmse, 2),
        'TierAgree_pct': round(ta, 2),
        'thresh_good': g, 'thresh_bad': b,
    })
    predictions[fname] = fvals
    quality_predictions[fname] = fvals
    print(f'  {fname:<46} TA={ta:.1f}%  rho={rho:.3f}  MAE={mae:.2f}')

formula_df = pd.DataFrame(formula_rows)
formula_df.to_csv(OUT_F, index=False)
print(f'\n✓ wrote {OUT_F}')

# ─── Correlation matrix: every predictor × {score, mqm, num_major} ───────────
print('\n[corr] predictor × {score, mqm_penalty, num_major}')
corr_rows = []
for predictor_name, q_vals in quality_predictions.items():
    series = pd.Series(q_vals)
    # vs score
    valid = series.notna() & pd.Series(y_score).notna()
    rho_s, _ = stats.spearmanr(series[valid], y_score[valid.values])
    pear_s, _ = stats.pearsonr(series[valid], y_score[valid.values])
    # vs mqm
    valid_m = series.notna() & ~np.isnan(y_mqm)
    valid_m_arr = valid_m.values
    if valid_m_arr.sum() > 10:
        # Higher quality should correlate negatively with MQM penalty
        rho_m, _ = stats.spearmanr(series[valid_m], y_mqm[valid_m_arr])
        pear_m, _ = stats.pearsonr(series[valid_m], y_mqm[valid_m_arr])
    else:
        rho_m, pear_m = np.nan, np.nan
    # vs num_major
    valid_j = series.notna() & ~np.isnan(y_num_major)
    valid_j_arr = valid_j.values
    if valid_j_arr.sum() > 10:
        rho_j, _ = stats.spearmanr(series[valid_j], y_num_major[valid_j_arr])
        pear_j, _ = stats.pearsonr(series[valid_j], y_num_major[valid_j_arr])
    else:
        rho_j, pear_j = np.nan, np.nan
    corr_rows.append({
        'predictor': predictor_name,
        'rho_vs_score': round(float(rho_s), 3),
        'pearson_vs_score': round(float(pear_s), 3),
        'rho_vs_mqm': round(float(rho_m), 3) if not np.isnan(rho_m) else None,
        'pearson_vs_mqm': round(float(pear_m), 3) if not np.isnan(pear_m) else None,
        'rho_vs_num_major': round(float(rho_j), 3) if not np.isnan(rho_j) else None,
        'pearson_vs_num_major': round(float(pear_j), 3) if not np.isnan(pear_j) else None,
    })

corr_df = pd.DataFrame(corr_rows).sort_values('rho_vs_score', ascending=False)
corr_df.to_csv(OUT_C, index=False)
print(f'✓ wrote {OUT_C}  (top: {corr_df.iloc[0]["predictor"]} ρ={corr_df.iloc[0]["rho_vs_score"]})')

# ─── Edge cases ───────────────────────────────────────────────────────────────
print('\n[edge cases]')
edges = []
for label, mask in [('score=0',     df['score'] == 0),
                    ('score<=10',   df['score'] <= 10),
                    ('score>=95',   df['score'] >= 95),
                    ('score=100',   df['score'] == 100)]:
    sub = df.loc[mask].copy()
    sub['_category'] = label
    edges.append(sub)

# Top blind spots: largest |best_predictor - human|
top_predictor_name = corr_df.iloc[0]['predictor']
top_q = pd.Series(quality_predictions[top_predictor_name])
diff = (top_q - df['score']).abs()
idx = diff.nlargest(10).index
sub = df.loc[idx].copy()
sub['_category'] = f'top_blind_for_{top_predictor_name[:20]}'
edges.append(sub)

edge_df = pd.concat(edges, ignore_index=False)
keep = ['_category', 'doc_id', 'system', 'src_lang', 'tgt_lang', 'score',
        'mqm_penalty', 'num_major', 'cometkiwi_xxl', 'metricx_hybrid_xxl', 'xcomet']
edge_df = edge_df[[c for c in keep if c in edge_df.columns]]
# Attach top predictor's quality + best ML quality
if top_predictor_name in quality_predictions:
    edge_df['_top_predictor_quality'] = pd.Series(quality_predictions[top_predictor_name]).loc[edge_df.index]
edge_df.to_csv(OUT_EDGE, index=False)
print(f'✓ wrote {OUT_EDGE}  edges={len(edge_df)}')

predictions.to_csv(OUT_PRED, index=False)
print(f'✓ wrote {OUT_PRED}')

# ─── Plots ────────────────────────────────────────────────────────────────────
sns.set_style('whitegrid')

# Heatmap: all predictors × 3 truth signals
print('[plot] correlation heatmap')
heat_df = corr_df.set_index('predictor')[['rho_vs_score', 'rho_vs_mqm', 'rho_vs_num_major']]
fig_h = max(8, 0.32 * len(heat_df))
fig, ax = plt.subplots(figsize=(8, fig_h))
sns.heatmap(heat_df, annot=True, fmt='.2f', cmap='RdBu_r', center=0,
            vmin=-1, vmax=1, cbar_kws={'shrink': 0.7}, ax=ax,
            linewidths=0.4, linecolor='#1f2d45')
ax.set_title('Spearman ρ: each predictor vs three truth signals\n(positive = quality predictor; negative for mqm/num_major = correctly inverse)',
             fontweight='bold', fontsize=11, pad=10)
ax.set_xlabel('')
plt.tight_layout()
plt.savefig(OUT_HEAT, dpi=200, bbox_inches='tight')
plt.close()
print(f'✓ wrote {OUT_HEAT}')

# Bar chart top predictors by ρ vs score
print('[plot] top predictors bar chart')
top20 = corr_df.head(20)
fig, ax = plt.subplots(figsize=(11, max(6, 0.33 * len(top20))))
colors = sns.color_palette('viridis', len(top20))
ax.barh(top20['predictor'][::-1], top20['rho_vs_score'][::-1], color=colors[::-1])
for i, (_, row) in enumerate(top20[::-1].iterrows()):
    ax.text(row['rho_vs_score'] + 0.005, i, f' ρ={row["rho_vs_score"]:.3f}',
            va='center', fontsize=9)
ax.set_xlabel('Spearman ρ vs human score')
ax.set_title('Top 20 predictors — ranked by correlation with human score',
             fontweight='bold')
ax.set_xlim(0, max(top20['rho_vs_score']) * 1.15)
plt.tight_layout()
plt.savefig(OUT_BARS, dpi=200, bbox_inches='tight')
plt.close()
print(f'✓ wrote {OUT_BARS}')

# Confusion matrices
print('[plot] confusion matrices')
b2_keys = sorted([k for k in confusions if k[0] == 'B2_has_major_clf'])
b3_keys = sorted([k for k in confusions if k[0] == 'B3_severity_3cls'])
n_cols = max(len(b2_keys), len(b3_keys), 1)
fig, axes = plt.subplots(2, n_cols, figsize=(3 * n_cols, 6))
for i, key in enumerate(b2_keys):
    cm, labels = confusions[key]
    ax = axes[0, i] if n_cols > 1 else axes[0]
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels,
                yticklabels=labels, ax=ax, cbar=False)
    ax.set_title(f'B2 {key[1]}', fontsize=9)
    ax.set_xlabel('pred'); ax.set_ylabel('true')
for i, key in enumerate(b3_keys):
    cm, labels = confusions[key]
    ax = axes[1, i] if n_cols > 1 else axes[1]
    sns.heatmap(cm, annot=True, fmt='d', cmap='Greens', xticklabels=labels,
                yticklabels=labels, ax=ax, cbar=False)
    ax.set_title(f'B3 {key[1]}', fontsize=9)
    ax.set_xlabel('pred'); ax.set_ylabel('true')
plt.tight_layout()
plt.savefig(OUT_CONF, dpi=200, bbox_inches='tight')
plt.close()
print(f'✓ wrote {OUT_CONF}')

# B2 calibration / ROC
print('[plot] calibration')
fig, ax = plt.subplots(figsize=(8, 7))
for key, (yt, yp) in calibrations.items():
    fpr, tpr, _ = roc_curve(yt, yp)
    auc = roc_auc_score(yt, yp)
    ax.plot(fpr, tpr, lw=1.6, label=f'{key[1]} AUC={auc:.3f}')
ax.plot([0, 1], [0, 1], '--', color='#94a3b8', alpha=0.6)
ax.set_xlabel('FPR'); ax.set_ylabel('TPR')
ax.set_title('B2 has-major: ROC on test set (n=900)')
ax.legend(loc='lower right', fontsize=9)
plt.tight_layout()
plt.savefig(OUT_CALI, dpi=200, bbox_inches='tight')
plt.close()
print(f'✓ wrote {OUT_CALI}')

# Scatter best ML + best formula vs human
print('[plot] scatter best vs human')
no_mqm_corr = corr_df[corr_df['predictor'].str.contains('no-MQM|A_score_reg', regex=True)]
top_no_mqm = no_mqm_corr.iloc[0]['predictor'] if len(no_mqm_corr) else None
top_overall = corr_df.iloc[0]['predictor']
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
ax = axes[0]
if top_no_mqm and top_no_mqm in quality_predictions:
    ax.scatter(quality_predictions[top_no_mqm], df['score'], alpha=0.4, s=18, color='#6366f1')
    ax.set_title(f'Best NO-MQM predictor: {top_no_mqm}\n(production candidate)')
ax.plot([0, 100], [0, 100], '--', color='#94a3b8', alpha=0.6)
ax.set_xlabel('predicted quality (0-100)'); ax.set_ylabel('human score')
ax.set_xlim(0, 100); ax.set_ylim(0, 100)

ax = axes[1]
ax.scatter(quality_predictions[top_overall], df['score'], alpha=0.4, s=18, color='#10b981')
ax.set_title(f'Best overall: {top_overall}\n(may use MQM — benchmark only)')
ax.plot([0, 100], [0, 100], '--', color='#94a3b8', alpha=0.6)
ax.set_xlabel('predicted quality'); ax.set_ylabel('human score')
ax.set_xlim(0, 100); ax.set_ylim(0, 100)
plt.tight_layout()
plt.savefig(OUT_SCAT, dpi=200, bbox_inches='tight')
plt.close()
print(f'✓ wrote {OUT_SCAT}')

# ─── JSON dump ────────────────────────────────────────────────────────────────
results = {
    'test_set': {
        'path': TEST_CSV,
        'n_rows': int(len(df)),
        'lp_breakdown': df.groupby(['src_lang', 'tgt_lang']).size().astype(int).to_dict().__str__(),
        'human_score_mean': float(df['score'].mean()),
        'human_score_std': float(df['score'].std()),
        'has_major_pct': float((df.num_major >= 1).mean() * 100),
    },
    'models': model_rows,
    'formulas': formula_rows,
    'correlations': corr_rows,
    'edge_cases_count': int(len(edge_df)),
    'top_predictor_overall': str(corr_df.iloc[0]['predictor']),
    'top_predictor_no_mqm': str(top_no_mqm) if top_no_mqm else None,
    'outputs': {
        'models_csv': OUT_M, 'formulas_csv': OUT_F, 'correlations_csv': OUT_C,
        'edge_csv': OUT_EDGE, 'predictions_csv': OUT_PRED,
        'corr_heatmap': OUT_HEAT, 'corr_bars': OUT_BARS,
        'confusion_png': OUT_CONF, 'calibration_png': OUT_CALI,
        'scatter_png': OUT_SCAT,
    },
}
with open(OUT_JSON, 'w') as f:
    json.dump(results, f, indent=2, default=str)
print(f'\n✓ wrote {OUT_JSON}')
print('done.')
