"""Human-in-the-loop alpha selection for AQI (§4).

Derives the single final blend weight alpha for the hybrid index

    AQI_H = (1 - alpha) * AQI_F7 + alpha * human

where AQI_F7 = 0.40*mx100 + 0.30*xc100 + 0.30*bert100 (linear MetricX-XXL norm),
and `human` is a single annotator's raw [0,100] score. No shrinkage, no z-norm.

Validation is HONEST: blend with one annotator and evaluate against the OTHER,
held-out annotator (and symmetric), then average the two directions. This never
scores the blend against the same human signal it contains.

Outputs:
  analysis/results/aqi_hitl_alpha.json
  paper_final/figures/fig_4_2_alpha_sweep.png
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "data" / "wmt25-all-segments-unified.csv"
OUT_DIR = ROOT / "analysis" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = OUT_DIR / "aqi_hitl_alpha.json"
FIG = ROOT / "paper_final" / "figures" / "fig_4_2_alpha_sweep.png"

TIER_BAD, TIER_GOOD = 60.0, 85.0
W_MX = 0.40  # MetricX-XXL weight in F7 (user's reference point)


def pear(x, y):
    m = ~(np.isnan(x) | np.isnan(y))
    return float(stats.pearsonr(x[m], y[m]).statistic)


def tier(s):
    return np.where(s < TIER_BAD, 0, np.where(s < TIER_GOOD, 1, 2))


def tier_acc(p, y):
    m = ~(np.isnan(p) | np.isnan(y))
    return float((tier(p[m]) == tier(y[m])).mean()) * 100.0


def mae(p, y):
    m = ~(np.isnan(p) | np.isnan(y))
    return float(np.mean(np.abs(p[m] - y[m])))


def main():
    df = pd.read_csv(CSV, low_memory=False)
    feats = ["bert_xxl_f1", "cometkiwi_xxl", "metricx_hybrid_xxl", "xcomet"]
    df = df.dropna(subset=feats + ["score_annotator1", "score_annotator2"]).reset_index(drop=True)
    n = len(df)

    mx100 = (1.0 - df["metricx_hybrid_xxl"] / 25.0).clip(0, 1) * 100.0
    xc100 = df["xcomet"] * 100.0
    bert100 = df["bert_xxl_f1"] * 100.0
    F7 = (0.40 * mx100 + 0.30 * xc100 + 0.30 * bert100).values

    a1 = df["score_annotator1"].values.astype(float)
    a2 = df["score_annotator2"].values.astype(float)
    avg = (a1 + a2) / 2.0

    inter_r = pear(a1, a2)
    inter_tier = tier_acc(a1, a2)
    f7_avg_rho = pear(F7, avg)
    f7_avg_tier = tier_acc(F7, avg)
    f7_avg_mae = mae(F7, avg)

    print(f"n = {n}")
    print(f"inter-annotator r(a1,a2) = {inter_r:.4f}  tier = {inter_tier:.1f}%")
    print(f"F7 auto-only vs avg-human: rho = {f7_avg_rho:.4f}  tier = {f7_avg_tier:.1f}%  mae = {f7_avg_mae:.2f}")

    # independent-annotator alpha sweep
    alphas = np.round(np.arange(0.0, 1.0001, 0.05), 2)
    rows = []
    for al in alphas:
        b1 = (1 - al) * F7 + al * a1   # human = a1 -> eval vs independent a2
        b2 = (1 - al) * F7 + al * a2   # human = a2 -> eval vs independent a1
        r1, r2 = pear(b1, a2), pear(b2, a1)
        rm = (r1 + r2) / 2
        tm = (tier_acc(b1, a2) + tier_acc(b2, a1)) / 2
        mm = (mae(b1, a2) + mae(b2, a1)) / 2
        rows.append({"alpha": float(al), "r_b1_vs_a2": r1, "r_b2_vs_a1": r2,
                     "mean_rho": rm, "tier": tm, "mae": mm})

    best = max(rows, key=lambda r: r["mean_rho"])
    auto = rows[0]
    print(f"\noptimum alpha = {best['alpha']:.2f}  mean_rho = {best['mean_rho']:.4f}  "
          f"tier = {best['tier']:.1f}%  mae = {best['mae']:.2f}")
    print(f"auto-only (alpha=0) mean_rho = {auto['mean_rho']:.4f}")
    print(f"gain = {best['mean_rho'] - auto['mean_rho']:+.4f}")

    json.dump({
        "n": n, "inter_r": inter_r, "inter_tier": inter_tier,
        "f7_avg_rho": f7_avg_rho, "f7_avg_tier": f7_avg_tier, "f7_avg_mae": f7_avg_mae,
        "w_mx": W_MX, "final_alpha": best["alpha"],
        "auto_only_rho": auto["mean_rho"], "best_rho": best["mean_rho"],
        "sweep": rows,
    }, open(OUT_JSON, "w"), indent=2)
    print(f"\nwrote {OUT_JSON}")

    # figure: mean rho vs alpha
    xs = [r["alpha"] for r in rows]
    ys = [r["mean_rho"] for r in rows]
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    ax.plot(xs, ys, "-o", color="#2b4a6b", markersize=4, linewidth=1.8, label="hybrid AQI_H")
    ax.axhline(auto["mean_rho"], color="#999", linestyle="--", linewidth=1.2,
               label=f"auto-only (α=0): ρ={auto['mean_rho']:.3f}")
    ax.axvline(W_MX, color="#c89d2c", linestyle=":", linewidth=1.3,
               label=f"w_mx = {W_MX:.2f}")
    ax.plot([best["alpha"]], [best["mean_rho"]], "o", color="#b04545", markersize=9, zorder=5)
    ax.annotate(f"α*={best['alpha']:.2f}\nρ={best['mean_rho']:.3f}",
                (best["alpha"], best["mean_rho"]),
                textcoords="offset points", xytext=(10, -28), fontsize=9, color="#b04545")
    ax.set_xlabel("α  (human-signal weight)")
    ax.set_ylabel("mean Pearson ρ (independent-annotator)")
    ax.set_title("Hybrid AQI vs α — validated against held-out annotator")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8, loc="lower center")
    fig.tight_layout()
    fig.savefig(FIG, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {FIG}")


if __name__ == "__main__":
    main()
