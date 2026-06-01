#!/usr/bin/env python3
"""
Multi-model AQI predictor training pipeline.

Targets:
  A   — score regression (n=3450)
  B1  — mqm_penalty regression (n=2850, en-es dropped)
  B2  — has_major binary classification (n=2850)
  B3  — severity 3-class classification (clean / minor-only / major-present)

Models (lightweight, fast inference):
  M1 Ridge / LogReg
  M2 RandomForest
  M3 HistGradientBoosting
  M4 LightGBM
  M5 XGBoost
  M6 MLP (32×32)
  M7 KNN (k=15)

Outputs:
  aqi_artifacts/models/{target}_{model}.pkl
  aqi_artifacts/model_leaderboard.csv
  aqi_artifacts/model_comparison.png
"""

import json
import os
import pickle
import time
import warnings

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import xgboost as xgb
from scipy import stats
from sklearn.ensemble import (HistGradientBoostingClassifier,
                               HistGradientBoostingRegressor,
                               RandomForestClassifier, RandomForestRegressor)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, f1_score, mean_absolute_error,
                              precision_score, recall_score, roc_auc_score)
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import KFold, cross_val_predict, cross_val_score
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

warnings.filterwarnings('ignore')

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..'))
CSV  = os.path.join(ROOT, 'data', 'wmt25-all-segments-unified.csv')

ART  = os.path.join(ROOT, 'aqi_artifacts')
MODELS_DIR = os.path.join(ART, 'models')
os.makedirs(MODELS_DIR, exist_ok=True)

OUT_LB   = os.path.join(ART, 'model_leaderboard.csv')
OUT_PNG  = os.path.join(ART, 'model_comparison.png')
OUT_JSON = os.path.join(ART, 'model_results.json')

FEATURES = ['bert_xxl_f1', 'chrf', 'cometkiwi_xxl',
            'metricx_hybrid_xxl', 'ter', 'xcomet']

SEED = 42
KF = KFold(n_splits=5, shuffle=True, random_state=SEED)


# ─── Load + derive targets ────────────────────────────────────────────────────
def parse_severity(errors_json, severity):
    if pd.isna(errors_json) or str(errors_json).strip() in ('[]', '', 'nan'):
        return 0
    try:
        return sum(1 for e in json.loads(errors_json) if e.get('severity') == severity)
    except Exception:
        return 0


print(f'[load] {CSV}')
df = pd.read_csv(CSV, low_memory=False)
print(f'  rows: {len(df)}')

# MQM penalty (mean across slots)
def _pen(s):
    """Empty list → 0 (clean). Truly missing (NaN) → NaN."""
    if pd.isna(s):
        return np.nan
    if str(s).strip() in ('[]', '', 'nan'):
        return 0.0
    try:
        es = json.loads(s)
        return sum(1 if e.get('severity') == 'minor'
                   else 5 if e.get('severity') == 'major'
                   else 0 for e in es)
    except Exception:
        return np.nan

df['pen1'] = df['errors_annotator1'].apply(_pen)
df['pen2'] = df['errors_annotator2'].apply(_pen)
df['mqm_penalty'] = df[['pen1', 'pen2']].mean(axis=1, skipna=True)
df.loc[df['errors_annotator1'].isna(), 'mqm_penalty'] = np.nan

# Major count for B2/B3
def _major(s):
    if pd.isna(s):
        return np.nan
    if str(s).strip() in ('[]', '', 'nan'):
        return 0
    try:
        return sum(1 for e in json.loads(s) if e.get('severity') == 'major')
    except Exception:
        return np.nan

df['maj1'] = df['errors_annotator1'].apply(_major)
df['maj2'] = df['errors_annotator2'].apply(_major)
df['num_major'] = df[['maj1', 'maj2']].mean(axis=1, skipna=True)
df.loc[df['errors_annotator1'].isna(), 'num_major'] = np.nan

print(f'  mqm available: {df.mqm_penalty.notna().sum()}')

# Impute features
X = df[FEATURES].copy().fillna(df[FEATURES].mean())

# Targets
targets = {
    'A_score_reg':       {'kind': 'reg',  'y': df['score'].values,
                          'mask': np.ones(len(df), dtype=bool)},
    'B1_mqm_penalty_reg':{'kind': 'reg',  'y': df['mqm_penalty'].values,
                          'mask': df['mqm_penalty'].notna().values},
    'B2_has_major_clf':  {'kind': 'bin',  'y': (df['num_major'] >= 1).astype(int).values,
                          'mask': df['num_major'].notna().values},
    'B3_severity_3cls':  {'kind': 'mclf',
                          'y': df['mqm_penalty'].apply(
                                  lambda v: np.nan if pd.isna(v)
                                  else 'clean' if v == 0
                                  else 'minor' if v <= 5
                                  else 'major').values,
                          'mask': df['mqm_penalty'].notna().values},
}

# ─── Model lineups ────────────────────────────────────────────────────────────
def reg_models():
    return {
        'M1_Ridge':        Pipeline([('s', StandardScaler()),
                                      ('m', Ridge(alpha=1.0, random_state=SEED))]),
        'M2_RandomForest': RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=-1),
        'M3_HistGB':       HistGradientBoostingRegressor(max_iter=300, max_depth=6, random_state=SEED),
        'M4_LightGBM':     lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=31,
                                              random_state=SEED, n_jobs=-1, verbose=-1),
        'M5_XGBoost':      xgb.XGBRegressor(n_estimators=400, max_depth=4, learning_rate=0.05,
                                             random_state=SEED, n_jobs=-1, verbosity=0),
        'M6_MLP':          Pipeline([('s', StandardScaler()),
                                      ('m', MLPRegressor(hidden_layer_sizes=(32, 32),
                                                          max_iter=500, random_state=SEED,
                                                          early_stopping=True))]),
        'M7_KNN':          Pipeline([('s', StandardScaler()),
                                      ('m', KNeighborsRegressor(n_neighbors=15))]),
    }

def clf_models(multi=False):
    return {
        'M1_LogReg':       Pipeline([('s', StandardScaler()),
                                      ('m', LogisticRegression(max_iter=2000,
                                                                random_state=SEED,
                                                                multi_class='auto' if multi else 'auto'))]),
        'M2_RandomForest': RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1),
        'M3_HistGB':       HistGradientBoostingClassifier(max_iter=300, max_depth=6, random_state=SEED),
        'M4_LightGBM':     lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=31,
                                               random_state=SEED, n_jobs=-1, verbose=-1),
        'M5_XGBoost':      xgb.XGBClassifier(n_estimators=400, max_depth=4, learning_rate=0.05,
                                              random_state=SEED, n_jobs=-1, verbosity=0,
                                              eval_metric='mlogloss' if multi else 'logloss'),
        'M6_MLP':          Pipeline([('s', StandardScaler()),
                                      ('m', MLPClassifier(hidden_layer_sizes=(32, 32),
                                                           max_iter=500, random_state=SEED,
                                                           early_stopping=True))]),
        'M7_KNN':          Pipeline([('s', StandardScaler()),
                                      ('m', KNeighborsClassifier(n_neighbors=15))]),
    }


# ─── Eval helpers ─────────────────────────────────────────────────────────────
def tier_label(v, good=85, bad=60):
    if pd.isna(v): return None
    return 'good' if v >= good else ('medium' if v >= bad else 'bad')


def eval_reg(y, ypred, target_kind='score'):
    mae  = float(mean_absolute_error(y, ypred))
    rmse = float(np.sqrt(((y - ypred) ** 2).mean()))
    rho, _ = stats.spearmanr(y, ypred)
    out = {'MAE': round(mae, 3), 'RMSE': round(rmse, 3),
           'Spearman_rho': round(float(rho), 3)}
    if target_kind == 'score':
        # Use human score thresholds (Good ≥ 85, Med ≥ 60)
        yt  = pd.Series(y).apply(lambda v: tier_label(v, 85, 60))
        ypt = pd.Series(ypred).apply(lambda v: tier_label(v, 85, 60))
        out['TierAgree_pct'] = round(float((yt == ypt).mean()) * 100, 2)
    elif target_kind == 'mqm':
        # MQM penalty tiers: 0=clean, 1-5=minor, >5=major (matches B3 logic)
        def _mqm_tier(v):
            if pd.isna(v): return None
            return 'clean' if v <= 0.5 else ('minor' if v <= 5 else 'major')
        yt  = pd.Series(y).apply(_mqm_tier)
        ypt = pd.Series(ypred).apply(_mqm_tier)
        out['TierAgree_pct'] = round(float((yt == ypt).mean()) * 100, 2)
    return out


def eval_bin(y, ypred_proba, ypred_label):
    return {
        'AUC':       round(float(roc_auc_score(y, ypred_proba)), 3),
        'Accuracy':  round(float(accuracy_score(y, ypred_label)), 3),
        'F1':        round(float(f1_score(y, ypred_label)), 3),
        'Precision': round(float(precision_score(y, ypred_label, zero_division=0)), 3),
        'Recall':    round(float(recall_score(y, ypred_label, zero_division=0)), 3),
    }


def eval_mclf(y, ypred_label):
    return {
        'Accuracy': round(float(accuracy_score(y, ypred_label)), 3),
        'MacroF1':  round(float(f1_score(y, ypred_label, average='macro', zero_division=0)), 3),
    }


# ─── Training loop ────────────────────────────────────────────────────────────
leaderboard = []
results_dump = {}

for tname, t in targets.items():
    print(f'\n══════ TARGET: {tname} ({t["kind"]}) ══════')
    Xt = X.loc[t['mask']].reset_index(drop=True).values
    yt = np.array([v for v, m in zip(t['y'], t['mask']) if m])
    # Drop rows where target itself is NaN (can happen for B1/B3 if mask incomplete)
    valid_y = ~pd.isna(yt) if yt.dtype != object else np.array([v is not None and not (isinstance(v, float) and np.isnan(v)) for v in yt])
    Xt = Xt[valid_y]
    yt = yt[valid_y]
    print(f'  n={len(Xt)}')

    # Encode str labels for B3 (XGBoost requires int)
    label_encoder = None
    if t['kind'] == 'mclf' and yt.dtype.kind in ('O', 'U', 'S'):
        label_encoder = LabelEncoder().fit(yt)
        yt_encoded = label_encoder.transform(yt)
    else:
        yt_encoded = yt

    if t['kind'] == 'reg':
        models = reg_models()
    elif t['kind'] == 'bin':
        models = clf_models(multi=False)
    else:
        models = clf_models(multi=True)

    # Decide regression-target kind for tier metric
    reg_target_kind = 'score' if tname == 'A_score_reg' else 'mqm'

    for mname, model in models.items():
        try:
            t_fit_start = time.perf_counter()
            # Per-fold metrics for honest std reporting
            fold_metrics = []
            ypred_full = np.empty_like(yt_encoded, dtype=float if t['kind'] == 'reg' else int)
            ypred_proba_full = None
            confusion = None

            for fold_idx, (tr, te) in enumerate(KF.split(Xt)):
                from sklearn.base import clone
                m = clone(model)
                m.fit(Xt[tr], yt_encoded[tr])
                if t['kind'] == 'reg':
                    yp = m.predict(Xt[te])
                    ypred_full[te] = yp
                    fold_metrics.append(eval_reg(yt_encoded[te], yp, target_kind=reg_target_kind))
                elif t['kind'] == 'bin':
                    yp_proba = m.predict_proba(Xt[te])[:, 1]
                    yp_lbl = (yp_proba >= 0.5).astype(int)
                    if ypred_proba_full is None:
                        ypred_proba_full = np.empty(len(yt_encoded), dtype=float)
                    ypred_proba_full[te] = yp_proba
                    ypred_full[te] = yp_lbl
                    fold_metrics.append(eval_bin(yt_encoded[te], yp_proba, yp_lbl))
                else:
                    yp_lbl = m.predict(Xt[te])
                    ypred_full[te] = yp_lbl
                    fold_metrics.append(eval_mclf(yt_encoded[te], yp_lbl))
            # Aggregate: mean ± std across folds
            keys = fold_metrics[0].keys()
            metrics = {k: round(float(np.mean([fm[k] for fm in fold_metrics])), 3) for k in keys}
            metrics_std = {f'{k}_std': round(float(np.std([fm[k] for fm in fold_metrics])), 3) for k in keys}
            metrics.update(metrics_std)
            # Confusion matrix for classification
            if t['kind'] in ('bin', 'mclf'):
                confusion = confusion_matrix(yt_encoded, ypred_full).tolist()
            cv_time = round(time.perf_counter() - t_fit_start, 2)

            # Refit on full data, save model
            t_fit_full = time.perf_counter()
            model.fit(Xt, yt_encoded)
            full_fit_time = round(time.perf_counter() - t_fit_full, 2)

            # Inference time: 1000 rows
            sample = Xt[:1000] if len(Xt) >= 1000 else Xt
            t_inf = time.perf_counter()
            _ = (model.predict_proba(sample) if t['kind'] in ('bin', 'mclf')
                 else model.predict(sample))
            inf_ms = round((time.perf_counter() - t_inf) * 1000, 3)

            # Save pickle (model + optional label_encoder for B3)
            pkl_path = os.path.join(MODELS_DIR, f'{tname}_{mname}.pkl')
            payload = {'model': model, 'label_encoder': label_encoder,
                       'feature_names': FEATURES, 'target_kind': t['kind']}
            with open(pkl_path, 'wb') as f:
                pickle.dump(payload, f)
            size_kb = round(os.path.getsize(pkl_path) / 1024, 1)

            row = {'target': tname, 'model': mname,
                   'fit_time_s': full_fit_time, 'cv_time_s': cv_time,
                   'inference_ms_per_1000': inf_ms, 'size_KB': size_kb,
                   **metrics}
            if confusion is not None:
                row['confusion_matrix'] = confusion
                if label_encoder is not None:
                    row['class_labels'] = label_encoder.classes_.tolist()
            leaderboard.append(row)
            results_dump.setdefault(tname, {})[mname] = row
            print(f'  {mname:<18}  {metrics}  fit={full_fit_time}s  inf={inf_ms}ms  size={size_kb}KB')
        except Exception as e:
            print(f'  {mname}: FAIL  {e}')
            leaderboard.append({'target': tname, 'model': mname, 'error': str(e)})

# Save leaderboard
lb_df = pd.DataFrame(leaderboard)
lb_df.to_csv(OUT_LB, index=False)
print(f'\n✓ wrote {OUT_LB}')

with open(OUT_JSON, 'w') as f:
    json.dump(results_dump, f, indent=2, default=str)
print(f'✓ wrote {OUT_JSON}')

# ─── Comparison plot (4 subplots, one per target) ─────────────────────────────
sns.set_style('whitegrid')
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
axes = axes.flatten()

primary = {'A_score_reg': 'TierAgree_pct',
           'B1_mqm_penalty_reg': 'Spearman_rho',
           'B2_has_major_clf': 'AUC',
           'B3_severity_3cls': 'MacroF1'}

for ax, (tname, primary_metric) in zip(axes, primary.items()):
    sub = lb_df[lb_df.target == tname].dropna(subset=[primary_metric]) if primary_metric in lb_df.columns else pd.DataFrame()
    if len(sub) == 0:
        ax.text(0.5, 0.5, f'{tname}\nno data', ha='center', va='center',
                transform=ax.transAxes, fontsize=14)
        continue
    sub = sub.sort_values(primary_metric, ascending=True)
    colors = sns.color_palette('viridis', len(sub))
    bars = ax.barh(sub['model'], sub[primary_metric], color=colors)
    ax.set_title(f'{tname} — {primary_metric}', fontweight='bold')
    ax.set_xlabel(primary_metric)
    for bar, v in zip(bars, sub[primary_metric]):
        ax.text(v, bar.get_y() + bar.get_height()/2,
                f' {v:.3f}', va='center', fontsize=9)

plt.tight_layout()
plt.savefig(OUT_PNG, dpi=200, bbox_inches='tight')
plt.close()
print(f'✓ wrote {OUT_PNG}')

# ─── Winner summary ───────────────────────────────────────────────────────────
print('\n══ WINNERS PER TARGET ══')
for tname, primary_metric in primary.items():
    sub = lb_df[lb_df.target == tname].dropna(subset=[primary_metric]) if primary_metric in lb_df.columns else pd.DataFrame()
    if len(sub) == 0:
        continue
    minimise = primary_metric in ('MAE', 'RMSE')
    winner_idx = sub[primary_metric].idxmin() if minimise else sub[primary_metric].idxmax()
    winner = sub.loc[winner_idx]
    print(f'  {tname}: {winner["model"]}  {primary_metric}={winner[primary_metric]}  '
          f'(MAE={winner.get("MAE", "—")}, AUC={winner.get("AUC", "—")}, '
          f'TierAgree={winner.get("TierAgree_pct", "—")}, MacroF1={winner.get("MacroF1", "—")})')
