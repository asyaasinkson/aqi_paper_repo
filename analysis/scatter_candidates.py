"""Generate scatter plots (AQI vs human score, 5-fold CV) for top candidate formulas in §3.

All candidates without LP calibration — honest auto-only setting.

Plots:
  fig_3_5_scatter_f7_linear.png    — F7-linear (0.40 mx_lin + 0.30 xc + 0.30 bert)
  fig_3_5_scatter_geo3.png         — Geo3 (mx_exp · xc · bert), no LP offset
  fig_3_5_scatter_ridge.png        — Ridge on six metrics, no LP offset
  fig_3_5_scatter_gradboost.png    — GradientBoosting on six metrics

Also re-generates fig_3_1_f7_linear_scatter.png for consistency.

5-fold KFold, shuffle=True, random_state=42.
"""
from __future__ import annotations

import pathlib
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy import stats
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = pathlib.Path(__file__).resolve().parent.parent
CSV = ROOT / "data" / "wmt25-all-segments-unified.csv"
FIG_DIR = ROOT / "paper_final" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
N_FOLDS = 5


def load():
    df = pd.read_csv(CSV).rename(columns={
        "bert_xxl_f1": "bert_f1",
        "cometkiwi_xxl": "cometkiwi",
        "metricx_hybrid_xxl": "metricx",
    })
    df = df.dropna(subset=["score", "metricx", "xcomet", "bert_f1", "chrf", "ter", "cometkiwi"]).reset_index(drop=True)
    df["lp"] = df["src_lang"].astype(str) + "→" + df["tgt_lang"].astype(str).str.split("_").str[0]
    df["mx_lin"] = np.clip(1 - df["metricx"] / 25.0, 0, 1) * 100
    df["mx_exp"] = np.exp(-df["metricx"] / 3.0) * 100
    df["xc100"] = df["xcomet"] * 100
    df["bert100"] = df["bert_f1"] * 100
    df["chrf_n"] = df["chrf"]
    df["ter_n"] = np.clip(1 - df["ter"], 0, 1) * 100
    df["ck100"] = df["cometkiwi"] * 100
    return df


def cv_f7_linear(df):
    base = 0.40 * df["mx_lin"].values + 0.30 * df["xc100"].values + 0.30 * df["bert100"].values
    pred = np.full(len(df), np.nan)
    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    for _, te in kf.split(np.arange(len(df))):
        pred[te] = base[te]
    return pred


def cv_geo3(df):
    """Geo3 = (mx_exp · xc · bert)^(1/3) · 100, no LP offset."""
    arr = np.clip(df[["mx_exp", "xc100", "bert100"]].values / 100.0, 1e-6, 1.0)
    base = np.exp(np.mean(np.log(arr), axis=1)) * 100.0
    pred = np.full(len(df), np.nan)
    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    for _, te in kf.split(np.arange(len(df))):
        pred[te] = base[te]
    return pred


def cv_ridge(df):
    """Ridge α=1 on six normalized metrics, no LP offset."""
    X = df[["mx_lin", "xc100", "bert100", "chrf_n", "ter_n", "ck100"]].values
    y = df["score"].values
    pred = np.full(len(df), np.nan)
    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    for tr, te in kf.split(np.arange(len(df))):
        pipe = Pipeline([("s", StandardScaler()), ("m", Ridge(alpha=1.0, random_state=SEED))])
        pipe.fit(X[tr], y[tr])
        pred[te] = pipe.predict(X[te])
    return pred


def cv_gradboost(df):
    """GradientBoosting on six metrics, no LP offset."""
    X = df[["mx_lin", "xc100", "bert100", "chrf_n", "ter_n", "ck100"]].values
    y = df["score"].values
    pred = np.full(len(df), np.nan)
    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    for tr, te in kf.split(np.arange(len(df))):
        m = GradientBoostingRegressor(random_state=SEED)
        m.fit(X[tr], y[tr])
        pred[te] = m.predict(X[te])
    return pred


def plot_scatter(y, pred, title, out_path, color="#2b4a6b"):
    mask = ~(np.isnan(y) | np.isnan(pred))
    yv, pv = y[mask], pred[mask]
    r = stats.pearsonr(yv, pv).statistic
    mae = float(np.mean(np.abs(yv - pv)))

    fig, ax = plt.subplots(figsize=(7.5, 7), dpi=130)
    ax.scatter(yv, pv, s=10, alpha=0.28, color=color, edgecolors="none")
    ax.plot([0, 100], [0, 100], "--", color="#888", lw=1)
    ax.axhline(60, color="#cccccc", lw=0.8)
    ax.axhline(85, color="#cccccc", lw=0.8)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Human score", fontsize=12)
    ax.set_ylabel("AQI prediction (5-fold CV)", fontsize=12)
    ax.set_title(f"{title}  —  ρ = {r:.3f}, MAE = {mae:.2f}, n = {len(yv)}", fontsize=12)
    ax.text(2, 92, "Good ≥ 85", fontsize=10, color="#555")
    ax.text(2, 73, "Medium 60–85", fontsize=10, color="#555")
    ax.text(2, 45, "Bad < 60", fontsize=10, color="#555")
    ax.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path, dpi=130)
    plt.close(fig)
    print(f"  wrote {out_path}  ρ={r:.4f}  MAE={mae:.2f}")


def main():
    df = load()
    print(f"loaded n = {len(df)}")
    y = df["score"].values

    print("\n[F7-linear]")
    pred_f7 = cv_f7_linear(df)
    plot_scatter(y, pred_f7, "F7-linear AQI", FIG_DIR / "fig_3_1_f7_linear_scatter.png", color="#2b4a6b")
    plot_scatter(y, pred_f7, "F7-linear AQI", FIG_DIR / "fig_3_5_scatter_f7_linear.png", color="#2b4a6b")

    print("\n[Geo3, no LP]")
    pred_geo = cv_geo3(df)
    plot_scatter(y, pred_geo, "AQI-Geo3 (no LP)", FIG_DIR / "fig_3_5_scatter_geo3.png", color="#c89d2c")

    print("\n[Ridge, no LP]")
    pred_ridge = cv_ridge(df)
    plot_scatter(y, pred_ridge, "Ridge (six metrics, no LP)", FIG_DIR / "fig_3_5_scatter_ridge.png", color="#2d7a3e")

    print("\n[GradientBoosting]")
    pred_gb = cv_gradboost(df)
    plot_scatter(y, pred_gb, "GradientBoosting (six metrics)", FIG_DIR / "fig_3_5_scatter_gradboost.png", color="#b04545")


if __name__ == "__main__":
    main()
