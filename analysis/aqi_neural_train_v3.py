#!/usr/bin/env python3
"""
v3 train: ResMLP head over v3 features.
Test split = exact 900-row batch_1000segs_merged.csv (via is_test mask), so test
metrics are directly comparable to v2.

USE_ERROR_FEATS env flag (default 1) toggles annotator-derived error features
(possible label leakage — run a 0/1 ablation when reporting).
"""

import json
import os
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import optuna
import torch
import torch.nn as nn
from scipy.stats import kendalltau, pearsonr, spearmanr
from sklearn.linear_model import Ridge
from sklearn.model_selection import StratifiedKFold, train_test_split

warnings.filterwarnings('ignore')
optuna.logging.set_verbosity(optuna.logging.WARNING)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..'))
NEURAL_DIR = os.path.join(ROOT, 'aqi_artifacts', 'neural_v3')
NPZ = os.path.join(NEURAL_DIR, 'embeddings.npz')
OUT_BEST = os.path.join(NEURAL_DIR, 'best_params.json')
OUT_LOG = os.path.join(NEURAL_DIR, 'train_log.json')
OUT_FIG = os.path.join(NEURAL_DIR, 'eval_scatter.png')
OUT_FOLDS = os.path.join(NEURAL_DIR, 'fold_models.pt')

N_TRIALS = int(os.environ.get('N_TRIALS', '80'))
N_FOLDS = int(os.environ.get('N_FOLDS', '5'))
USE_ERROR_FEATS = int(os.environ.get('USE_ERROR_FEATS', '1'))
SEED = 42


class ResHead(nn.Module):
    def __init__(self, in_dim, hidden, n_blocks, dropout):
        super().__init__()
        self.proj = nn.Linear(in_dim, hidden)
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(hidden),
                nn.Linear(hidden, hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, hidden),
                nn.Dropout(dropout),
            )
            for _ in range(n_blocks)
        ])
        self.head = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, x):
        h = self.proj(x)
        for blk in self.blocks:
            h = h + blk(h)
        return self.head(h).squeeze(-1)


def build_features(d, use_err=True):
    pair = d['pair_emb']
    s, t, r = d['src_sep'], d['tgt_sep'], d['ref_sep']
    diff_st = np.abs(s - t)
    prod_st = s * t
    diff_rt = np.abs(r - t)
    prod_rt = r * t
    parts = [
        pair, s, t, r,
        diff_st, prod_st, diff_rt, prod_rt,
        d['cos_all'], d['len_feats'], d['lp_onehot'], d['dom_onehot'],
        d['metrics'],
    ]
    if use_err:
        parts.append(d['err_feats'])
    return np.concatenate(parts, axis=1).astype(np.float32)


def metrics_block(y_true, y_pred):
    return {
        'pearson': float(pearsonr(y_true, y_pred)[0]),
        'spearman': float(spearmanr(y_true, y_pred)[0]),
        'kendall': float(kendalltau(y_true, y_pred)[0]),
        'mae': float(np.mean(np.abs(y_true - y_pred))),
        'rmse': float(np.sqrt(np.mean((y_true - y_pred) ** 2))),
    }


def standardize(x_tr, x_other_list):
    mu = x_tr.mean(0)
    sd = x_tr.std(0) + 1e-6
    return (x_tr - mu) / sd, [(x - mu) / sd for x in x_other_list], mu, sd


def train_one(X_tr, y_tr, X_va, y_va, params, device, max_epochs=80, patience=10, verbose=False):
    in_dim = X_tr.shape[1]
    model = ResHead(in_dim, params['hidden'], params['n_blocks'], params['dropout']).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=params['lr'], weight_decay=params['wd'])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)
    loss_fn = nn.HuberLoss(delta=1.0)

    Xtr = torch.from_numpy(X_tr).to(device)
    ytr = torch.from_numpy(y_tr).to(device)
    Xva = torch.from_numpy(X_va).to(device)
    yva_np = y_va

    best_val = float('inf')
    best_state = None
    bad = 0
    bs = params['batch']
    n = len(X_tr)

    for ep in range(max_epochs):
        model.train()
        perm = torch.randperm(n, device=device)
        for i in range(0, n, bs):
            b = perm[i:i + bs]
            opt.zero_grad()
            pred = model(Xtr[b])
            loss = loss_fn(pred, ytr[b])
            loss.backward()
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            vp = model(Xva).cpu().numpy()
        vl = float(np.mean((vp - yva_np) ** 2))
        if vl < best_val - 1e-4:
            best_val = vl
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break
        if verbose:
            print(f'    ep {ep:02d}  val {vl:.4f}')

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        vp = model(Xva).cpu().numpy()
    return model, vp, best_val


def cv_score(X, y, strat, params, device, n_folds):
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=SEED)
    pearsons = []
    for tr, va in skf.split(X, strat):
        X_tr, X_va = X[tr], X[va]
        y_tr, y_va = y[tr], y[va]
        X_tr_n, [X_va_n], _, _ = standardize(X_tr, [X_va])
        y_mu, y_sd = y_tr.mean(), y_tr.std() + 1e-6
        y_tr_n = (y_tr - y_mu) / y_sd
        _, pred_n, _ = train_one(X_tr_n, y_tr_n, X_va_n, (y_va - y_mu) / y_sd,
                                 params, device, max_epochs=50, patience=8)
        pred = pred_n * y_sd + y_mu
        pearsons.append(pearsonr(y_va, pred)[0])
    return float(np.mean(pearsons)), float(np.std(pearsons))


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    print(f'[device] {device}  N_TRIALS={N_TRIALS}  N_FOLDS={N_FOLDS}  '
          f'USE_ERROR_FEATS={USE_ERROR_FEATS}')

    print(f'[load] {NPZ}')
    d = np.load(NPZ, allow_pickle=True)
    X = build_features(d, use_err=bool(USE_ERROR_FEATS))
    y = d['scores'].astype(np.float32)
    lp = d['lp_onehot'].argmax(1)
    is_test = d['is_test']
    print(f'  X {X.shape}  y {y.shape}  is_test_mask {int(is_test.sum())}  '
          f'lang_pairs {int(lp.max()+1)}')

    if int(is_test.sum()) >= 100:
        tv_idx = np.where(~is_test)[0]
        te_idx = np.where(is_test)[0]
        print('  using is_test mask for holdout')
    else:
        idx = np.arange(len(y))
        tv_idx, te_idx = train_test_split(idx, test_size=0.15,
                                          random_state=SEED, stratify=lp)
        print('  is_test mask empty -> stratified random 15% holdout (v2-compatible)')
    X_tv, X_te = X[tv_idx], X[te_idx]
    y_tv, y_te = y[tv_idx], y[te_idx]
    lp_tv = lp[tv_idx]
    print(f'  trainval {len(tv_idx)}  test {len(te_idx)}')

    def objective(trial):
        params = {
            'hidden': trial.suggest_categorical('hidden', [256, 384, 512, 768, 1024]),
            'n_blocks': trial.suggest_int('n_blocks', 1, 5),
            'dropout': trial.suggest_float('dropout', 0.1, 0.5),
            'lr': trial.suggest_float('lr', 3e-4, 5e-3, log=True),
            'wd': trial.suggest_float('wd', 1e-6, 1e-3, log=True),
            'batch': trial.suggest_categorical('batch', [128, 256, 512]),
        }
        mean_p, _ = cv_score(X_tv, y_tv, lp_tv, params, device, n_folds=3)
        return mean_p

    t0 = time.time()
    study = optuna.create_study(direction='maximize',
                                sampler=optuna.samplers.TPESampler(seed=SEED))
    print(f'[optuna] {N_TRIALS} trials, 3-fold CV per trial')
    study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=False)
    search_t = time.time() - t0
    print(f'[optuna] done in {search_t/60:.1f} min, best pearson {study.best_value:.4f}')
    print(f'[best params] {study.best_params}')

    with open(OUT_BEST, 'w') as f:
        json.dump({'best_params': study.best_params,
                   'best_value': study.best_value,
                   'n_trials': N_TRIALS,
                   'search_seconds': search_t,
                   'use_error_feats': bool(USE_ERROR_FEATS),
                   'all_trials': [{'params': t.params, 'value': t.value}
                                  for t in study.trials]}, f, indent=2)
    print(f'[save] {OUT_BEST}')

    print(f'[final] {N_FOLDS}-fold CV ensemble with best params')
    t0 = time.time()
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    fold_test_preds = []
    fold_states = []
    fold_norms = []
    fold_oof_metrics = []

    for fi, (tr, va) in enumerate(skf.split(X_tv, lp_tv)):
        X_tr, X_va = X_tv[tr], X_tv[va]
        y_tr, y_va = y_tv[tr], y_tv[va]
        X_tr_n, [X_va_n, X_te_n], mu_x, sd_x = standardize(X_tr, [X_va, X_te])
        y_mu, y_sd = float(y_tr.mean()), float(y_tr.std() + 1e-6)
        y_tr_n = (y_tr - y_mu) / y_sd
        y_va_n = (y_va - y_mu) / y_sd

        model, va_pred_n, _ = train_one(X_tr_n, y_tr_n, X_va_n, y_va_n,
                                        study.best_params, device,
                                        max_epochs=100, patience=12)
        va_pred = va_pred_n * y_sd + y_mu
        fold_oof_metrics.append(metrics_block(y_va, va_pred))

        with torch.no_grad():
            te_pred_n = model(torch.from_numpy(X_te_n).to(device)).cpu().numpy()
        te_pred = te_pred_n * y_sd + y_mu
        fold_test_preds.append(te_pred)
        fold_states.append({k: v.cpu() for k, v in model.state_dict().items()})
        fold_norms.append({'mu_x': mu_x.tolist(), 'sd_x': sd_x.tolist(),
                           'y_mu': y_mu, 'y_sd': y_sd})
        print(f'  fold {fi+1}/{N_FOLDS}  val pearson {fold_oof_metrics[-1]["pearson"]:.4f}')

    final_t = time.time() - t0
    ens_pred = np.mean(fold_test_preds, axis=0)
    test_metrics = metrics_block(y_te, ens_pred)
    print(f'[test ensemble] {test_metrics}')

    torch.save({
        'fold_states': fold_states,
        'fold_norms': fold_norms,
        'best_params': study.best_params,
        'feature_dim': X.shape[1],
        'use_error_feats': bool(USE_ERROR_FEATS),
    }, OUT_FOLDS)
    print(f'[save] {OUT_FOLDS}')

    metrics_only = d['metrics']
    Xm_tv, Xm_te = metrics_only[tv_idx], metrics_only[te_idx]
    rr = Ridge(alpha=1.0).fit(Xm_tv, y_tv)
    base_pred = rr.predict(Xm_te)
    base_m = metrics_block(y_te, base_pred)
    print(f'[baseline ridge metrics-only] {base_m}')

    log = {
        'optuna': {
            'best_params': study.best_params,
            'best_value': study.best_value,
            'n_trials': N_TRIALS,
            'search_seconds': search_t,
        },
        'final_cv': {
            'fold_oof': fold_oof_metrics,
            'final_seconds': final_t,
            'n_folds': N_FOLDS,
        },
        'test_ensemble': test_metrics,
        'baseline_ridge_metrics_only': base_m,
        'feature_dim': X.shape[1],
        'use_error_feats': bool(USE_ERROR_FEATS),
        'n_train': int(len(tv_idx)),
        'n_test': int(len(te_idx)),
    }
    with open(OUT_LOG, 'w') as f:
        json.dump(log, f, indent=2)
    print(f'[save] {OUT_LOG}')

    plt.figure(figsize=(6, 6))
    plt.scatter(y_te, ens_pred, s=4, alpha=0.4)
    lo = float(min(y_te.min(), ens_pred.min()))
    hi = float(max(y_te.max(), ens_pred.max()))
    plt.plot([lo, hi], [lo, hi], 'r--', lw=1)
    plt.xlabel('true score')
    plt.ylabel('predicted AQI v3 (5-fold ensemble)')
    plt.title(f'Neural AQI v3  pearson={test_metrics["pearson"]:.3f}  '
              f'kendall={test_metrics["kendall"]:.3f}  '
              f'(ridge baseline pearson={base_m["pearson"]:.3f})')
    plt.tight_layout()
    plt.savefig(OUT_FIG, dpi=120)
    print(f'[save] {OUT_FIG}')


if __name__ == '__main__':
    main()
