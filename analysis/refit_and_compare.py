"""Refit F7 weights for linear vs exp MetricX normalization and compute all finalist metrics.

Outputs:
- analysis/finalists_metrics.json — machine-readable numbers
- analysis/finalists_report.html — human-readable sanity report

Decision context (see plan): equal-billing F7-linear vs F7-exp, both auto-only (no human),
LP offsets reported separately as optional calibration. Geomean variants are recomputed
as reference-based (use MetricX_exp and BERT, not reference-free).
"""
import json
import math
import pathlib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import pearsonr, spearmanr
from sklearn.model_selection import KFold

ROOT = pathlib.Path(__file__).resolve().parent.parent
CSV = ROOT / "data" / "wmt25-all-segments-unified.csv"
OUT_JSON = ROOT / "analysis" / "finalists_metrics.json"
OUT_HTML = ROOT / "analysis" / "finalists_report.html"

SEED = 42
N_FOLDS = 5
TIER_BAD = 60.0
TIER_GOOD = 85.0


def tier_of(s):
    return np.where(s < TIER_BAD, "bad", np.where(s < TIER_GOOD, "med", "good"))


def metrics(pred, y):
    mask = ~(np.isnan(pred) | np.isnan(y))
    p = pred[mask]
    yt = y[mask]
    if len(p) < 5:
        return dict(pearson=float("nan"), spearman=float("nan"), tier=float("nan"), mae=float("nan"), n=int(mask.sum()))
    pe = pearsonr(p, yt).statistic
    sp = spearmanr(p, yt).statistic
    tier = float((tier_of(p) == tier_of(yt)).mean()) * 100.0
    mae = float(np.mean(np.abs(p - yt)))
    return dict(pearson=float(pe), spearman=float(sp), tier=float(tier), mae=float(mae), n=int(mask.sum()))


def load_data():
    df = pd.read_csv(CSV)
    g = df.rename(columns={
        "bert_xxl_f1": "bert_f1",
        "cometkiwi_xxl": "cometkiwi",
        "metricx_hybrid_xxl": "metricx",
    })
    g = g[["doc_id", "src_lang", "tgt_lang", "system", "score",
           "bert_f1", "chrf", "cometkiwi", "metricx", "ter", "xcomet"]].copy()
    g = g.dropna(subset=["score", "metricx", "xcomet", "bert_f1", "chrf", "ter", "cometkiwi"])
    g["lp"] = g["src_lang"].astype(str) + "→" + g["tgt_lang"].astype(str).str.split("_").str[0]
    # normalizations to 0–100
    g["mx_lin"] = np.clip(1.0 - g["metricx"] / 25.0, 0, 1) * 100.0
    g["mx_exp"] = np.exp(-g["metricx"] / 3.0) * 100.0
    g["xc100"] = g["xcomet"] * 100.0
    g["bert100"] = g["bert_f1"] * 100.0
    g["chrf_n"] = g["chrf"]  # already 0–100
    g["ter_n"] = np.clip(1.0 - g["ter"], 0, 1) * 100.0
    g["ck100"] = g["cometkiwi"] * 100.0
    return g


def fit_constrained_weights(X, y):
    """Fit 3 weights w≥0, sum=1, minimize MSE."""
    def loss(w):
        pred = X @ w
        return float(np.mean((pred - y) ** 2))
    cons = ({"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},)
    bnds = [(0.0, 1.0)] * X.shape[1]
    x0 = np.array([1.0 / X.shape[1]] * X.shape[1])
    res = minimize(loss, x0, method="SLSQP", bounds=bnds, constraints=cons,
                   options={"maxiter": 500, "ftol": 1e-9})
    return res.x


def cv_predict_f7(df, mx_col, weights, add_lp=False):
    """5-fold CV: refit (optional) and predict.
    If weights is None, refit constrained weights on train fold; else use fixed weights.
    add_lp: estimate per-LP offset on train, apply on test.
    Returns array of predictions aligned with df row order.
    """
    pred = np.full(len(df), np.nan)
    used_weights = []
    used_offsets = []
    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    X_all = df[[mx_col, "xc100", "bert100"]].values
    y_all = df["score"].values
    idx_all = np.arange(len(df))
    for train_idx, test_idx in kf.split(idx_all):
        X_tr, y_tr = X_all[train_idx], y_all[train_idx]
        if weights is None:
            w = fit_constrained_weights(X_tr, y_tr)
        else:
            w = np.array(weights, dtype=float)
        used_weights.append(w.tolist())
        base_tr = X_tr @ w
        base_te = X_all[test_idx] @ w
        offsets = {}
        if add_lp:
            lp_tr = df.iloc[train_idx]["lp"].values
            resid = y_tr - base_tr
            for lp in np.unique(lp_tr):
                offsets[lp] = float(np.mean(resid[lp_tr == lp]))
            lp_te = df.iloc[test_idx]["lp"].values
            shift = np.array([offsets.get(lp, 0.0) for lp in lp_te])
            base_te = base_te + shift
        used_offsets.append(offsets)
        pred[test_idx] = base_te
    avg_w = np.mean(np.array(used_weights), axis=0).tolist()
    return pred, avg_w, used_offsets


def cv_predict_geomean(df, cols, add_lp=False):
    """Geometric mean of metrics scaled to [0,1]; predict 0–100. No fitted weights."""
    pred_all = np.full(len(df), np.nan)
    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    arr = df[cols].values / 100.0  # all already 0–100
    # clip tiny to avoid log(0)
    arr = np.clip(arr, 1e-6, 1.0)
    base = np.exp(np.mean(np.log(arr), axis=1)) * 100.0
    y_all = df["score"].values
    idx_all = np.arange(len(df))
    for train_idx, test_idx in kf.split(idx_all):
        base_te = base[test_idx]
        if add_lp:
            lp_tr = df.iloc[train_idx]["lp"].values
            resid = y_all[train_idx] - base[train_idx]
            offsets = {lp: float(np.mean(resid[lp_tr == lp])) for lp in np.unique(lp_tr)}
            lp_te = df.iloc[test_idx]["lp"].values
            shift = np.array([offsets.get(lp, 0.0) for lp in lp_te])
            base_te = base_te + shift
        pred_all[test_idx] = base_te
    return pred_all


def lp_offsets_full(df, mx_col, weights):
    """Final published per-LP offsets: 5-fold CV residual means → reported per LP."""
    pred, _, _ = cv_predict_f7(df, mx_col, weights, add_lp=False)
    resid = df["score"].values - pred
    out = {}
    for lp in sorted(df["lp"].unique()):
        m = df["lp"].values == lp
        out[lp] = float(np.mean(resid[m]))
    return out


def main():
    df = load_data()
    n = len(df)
    print(f"Loaded {n} segments, {df['lp'].nunique()} LPs: {sorted(df['lp'].unique())}")
    y = df["score"].values

    results = {"n_segments": n, "lps": sorted(df["lp"].unique()), "tier_thresholds": [TIER_BAD, TIER_GOOD]}

    # --- Refit weights on full data (for reporting "final" weights) ---
    X_lin = df[["mx_lin", "xc100", "bert100"]].values
    X_exp = df[["mx_exp", "xc100", "bert100"]].values
    w_lin_full = fit_constrained_weights(X_lin, y).tolist()
    w_exp_full = fit_constrained_weights(X_exp, y).tolist()
    results["refit_weights"] = {
        "linear": {"w_mx": w_lin_full[0], "w_xc": w_lin_full[1], "w_bert": w_lin_full[2]},
        "exp": {"w_mx": w_exp_full[0], "w_xc": w_exp_full[1], "w_bert": w_exp_full[2]},
    }
    print(f"Refit linear weights (full): {w_lin_full}")
    print(f"Refit exp weights (full):    {w_exp_full}")

    # --- Manual weights (current paper) ---
    manual = [0.40, 0.30, 0.30]

    runs = []
    for label, mx_col, weights, add_lp in [
        ("F7-linear refit, no LP", "mx_lin", None, False),
        ("F7-linear refit, +LP", "mx_lin", None, True),
        ("F7-exp refit, no LP", "mx_exp", None, False),
        ("F7-exp refit, +LP", "mx_exp", None, True),
        ("F7-linear manual 40/30/30, no LP", "mx_lin", manual, False),
        ("F7-linear manual 40/30/30, +LP", "mx_lin", manual, True),
        ("F7-exp manual 40/30/30, no LP", "mx_exp", manual, False),
        ("F7-exp manual 40/30/30, +LP", "mx_exp", manual, True),
    ]:
        pred, avg_w, _ = cv_predict_f7(df, mx_col, weights, add_lp=add_lp)
        m = metrics(pred, y)
        m["label"] = label
        m["mx_col"] = mx_col
        m["weights_avg_cv"] = avg_w
        m["add_lp"] = add_lp
        runs.append(m)
        print(f"  {label:45s} ρ={m['pearson']:.4f}  sp={m['spearman']:.4f}  tier={m['tier']:.1f}%  mae={m['mae']:.2f}")

    # --- Geomean variants (no human, reference-based with MetricX_exp + BERT) ---
    for label, cols in [
        ("Geo3-ref (mx_exp · xc · bert)", ["mx_exp", "xc100", "bert100"]),
        ("Geo4 (mx_exp · xc · bert · chrf)", ["mx_exp", "xc100", "bert100", "chrf_n"]),
        ("Geo5 (ter · chrf · bert · xc · mx_exp)", ["ter_n", "chrf_n", "bert100", "xc100", "mx_exp"]),
    ]:
        # global (no fold) for headline; also CV with LP offsets to show parity
        arr = np.clip(df[cols].values / 100.0, 1e-6, 1.0)
        base = np.exp(np.mean(np.log(arr), axis=1)) * 100.0
        m_global = metrics(base, y)
        m_global["label"] = label + " (no LP)"
        m_global["mx_col"] = "mx_exp"
        runs.append(m_global)
        print(f"  {m_global['label']:45s} ρ={m_global['pearson']:.4f}  sp={m_global['spearman']:.4f}  tier={m_global['tier']:.1f}%  mae={m_global['mae']:.2f}")

        pred_lp = cv_predict_geomean(df, cols, add_lp=True)
        m_lp = metrics(pred_lp, y)
        m_lp["label"] = label + " (+LP)"
        m_lp["mx_col"] = "mx_exp"
        runs.append(m_lp)
        print(f"  {m_lp['label']:45s} ρ={m_lp['pearson']:.4f}  sp={m_lp['spearman']:.4f}  tier={m_lp['tier']:.1f}%  mae={m_lp['mae']:.2f}")

    results["runs"] = runs

    # --- Published LP offsets (manual weights, F7-exp and F7-lin) for §3.8 ---
    results["lp_offsets_published"] = {
        "F7-exp (0.40/0.30/0.30)": lp_offsets_full(df, "mx_exp", manual),
        "F7-linear (0.40/0.30/0.30)": lp_offsets_full(df, "mx_lin", manual),
    }
    print("LP offsets (F7-exp manual):", results["lp_offsets_published"]["F7-exp (0.40/0.30/0.30)"])
    print("LP offsets (F7-lin manual):", results["lp_offsets_published"]["F7-linear (0.40/0.30/0.30)"])

    OUT_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"\nWrote {OUT_JSON}")

    # --- Sanity HTML report ---
    rows = []
    for r in runs:
        rows.append(
            f"<tr><td>{r['label']}</td><td>{r['pearson']:.4f}</td><td>{r['spearman']:.4f}</td>"
            f"<td>{r['tier']:.1f}%</td><td>{r['mae']:.2f}</td><td>{r['n']}</td></tr>"
        )
    html = (
        "<!DOCTYPE html><html><head><meta charset='UTF-8'><title>AQI finalists report</title>"
        "<style>body{font-family:-apple-system,sans-serif;max-width:1000px;margin:24px auto;padding:0 16px;}"
        "table{border-collapse:collapse;width:100%;font-size:0.92rem;}"
        "th,td{border:1px solid #ccc;padding:6px 10px;text-align:left;}"
        "th{background:#eee;}h2{margin-top:30px;}</style></head><body>"
        f"<h1>AQI Finalists — Numbers Report</h1>"
        f"<p>n={n}, LPs: {', '.join(sorted(df['lp'].unique()))}</p>"
        f"<h2>Refit weights (constrained, full data)</h2>"
        f"<table><tr><th>Norm</th><th>w_mx</th><th>w_xc</th><th>w_bert</th></tr>"
        f"<tr><td>linear</td><td>{w_lin_full[0]:.3f}</td><td>{w_lin_full[1]:.3f}</td><td>{w_lin_full[2]:.3f}</td></tr>"
        f"<tr><td>exp</td><td>{w_exp_full[0]:.3f}</td><td>{w_exp_full[1]:.3f}</td><td>{w_exp_full[2]:.3f}</td></tr></table>"
        f"<h2>All runs (5-fold CV)</h2>"
        f"<table><tr><th>Variant</th><th>Pearson</th><th>Spearman</th><th>Tier</th><th>MAE</th><th>n</th></tr>"
        f"{''.join(rows)}</table>"
        f"<h2>Published LP offsets (manual 0.40/0.30/0.30)</h2>"
        f"<pre>{json.dumps(results['lp_offsets_published'], indent=2, ensure_ascii=False)}</pre>"
        "</body></html>"
    )
    OUT_HTML.write_text(html)
    print(f"Wrote {OUT_HTML}")


if __name__ == "__main__":
    main()
