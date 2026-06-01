"""MetricX-XXL normalization comparison (for §2.4).

Question: which normalization shape best preserves the linear signal already present
in raw MetricX vs human score, on a [0, 100] higher-is-better scale?

Anchor: Pearson(-raw MetricX, human score). No monotonic affine transform can change
this on Pearson. Spearman is identical across all monotonic transforms.

Shapes shown:
  - raw MetricX (anchor)
  - mx_lin    = clip(1 - mx/25, 0, 1) · 100
  - mx_exp(3) = exp(-mx/3) · 100

(τ-sweep and higher-parameter shapes were explored separately and did not give a
meaningful gain over linear under honest 5-fold CV — mentioned but not displayed.)

Outputs:
  analysis/results/aqi_mx_normalization.json
  analysis/results/aqi_mx_normalization.html  (standalone report)
"""
from __future__ import annotations

import base64
import io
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
OUT_JSON = OUT_DIR / "aqi_mx_normalization.json"
OUT_HTML = OUT_DIR / "aqi_mx_normalization.html"
OUT_FIG = ROOT / "paper_final" / "figures" / "fig_2_4_3_mx_norm_shapes.png"
OUT_FIG.parent.mkdir(parents=True, exist_ok=True)

SEED = 42
TIER_BAD, TIER_GOOD = 60.0, 85.0
MX_MAX = 25.0


# ─────────────────────────── helpers ───────────────────────────
def pear(x, y):
    m = ~(np.isnan(x) | np.isnan(y))
    return float(stats.pearsonr(x[m], y[m]).statistic)


def spear(x, y):
    m = ~(np.isnan(x) | np.isnan(y))
    return float(stats.spearmanr(x[m], y[m]).statistic)


def mae(p, y):
    m = ~(np.isnan(p) | np.isnan(y))
    return float(np.mean(np.abs(p[m] - y[m])))


def tier(s):
    return np.where(s < TIER_BAD, 0, np.where(s < TIER_GOOD, 1, 2))


def tier_acc(p, y):
    m = ~(np.isnan(p) | np.isnan(y))
    return float((tier(p[m]) == tier(y[m])).mean()) * 100.0


def mx_lin(mx):
    return np.clip(1.0 - mx / MX_MAX, 0.0, 1.0) * 100.0


def mx_exp(mx, tau):
    return np.exp(-mx / tau) * 100.0


def raw_scaled(mx):
    """Raw MetricX shown on [0,100] scale only for visual overlay: invert + min-max.
    Pearson/Spearman against human are computed on -mx (negation), not on this rescaled form."""
    return (1.0 - mx / MX_MAX) * 100.0  # identical to mx_lin without clip — used only for the figure


# ─────────────────────────── figure ───────────────────────────
def fig_to_b64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def fig_shapes():
    xs = np.linspace(0, MX_MAX, 500)
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    # raw mx — show as the negated, min-max rescaled line so all three curves share [0,100] y-axis
    ax.plot(xs, raw_scaled(xs), label="raw MetricX-XXL  (anchor; shown as −mx rescaled to [0,100])",
            color="#777", linewidth=1.5, linestyle=":")
    ax.plot(xs, mx_lin(xs), label="mx_lin = clip(1 − mx/25, 0, 1) · 100",
            color="#2b4a6b", linewidth=2.2)
    ax.plot(xs, mx_exp(xs, 3.0), label="mx_exp(τ = 3) = exp(−mx/3) · 100",
            color="#c89d2c", linewidth=2.2)
    # tier bands
    ax.axhspan(85, 100, alpha=0.08, color="#2d7a3e")
    ax.axhspan(60, 85, alpha=0.08, color="#c89d2c")
    ax.axhspan(0, 60, alpha=0.08, color="#b04545")
    ax.set_xlabel("raw MetricX-XXL  (lower-is-better, error scale)")
    ax.set_ylabel("normalized score (0–100, higher-is-better)")
    ax.set_title("MetricX-XXL normalization shapes")
    ax.set_xlim(0, MX_MAX)
    ax.set_ylim(-2, 102)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=9, loc="upper right")
    return fig_to_b64(fig)


# ─────────────────────────── main ───────────────────────────
def main():
    print(f"[load] {CSV}")
    df = pd.read_csv(CSV, low_memory=False)
    df = df.dropna(subset=["metricx_hybrid_xxl", "score"]).reset_index(drop=True)
    mx = df["metricx_hybrid_xxl"].values.astype(float)
    y = df["score"].values.astype(float)
    n = len(df)
    print(f"  n = {n}")

    q = np.percentile(mx, [5, 25, 50, 75, 95])
    raw_stats = {
        "n": n, "min": float(mx.min()), "max": float(mx.max()),
        "mean": float(mx.mean()), "median": float(np.median(mx)),
        "std": float(mx.std()),
        "q05": float(q[0]), "q25": float(q[1]), "q50": float(q[2]),
        "q75": float(q[3]), "q95": float(q[4]),
    }

    # raw anchor (negated for higher-is-better)
    raw_pear = pear(-mx, y)
    raw_spear = spear(-mx, y)
    # raw MAE: only meaningful after putting on the same scale as human; equivalent to mx_lin MAE
    raw_pred_for_mae = mx_lin(mx)  # mx_lin is the canonical affine map of -mx to [0,100]
    raw_mae = mae(raw_pred_for_mae, y)
    raw_tier = tier_acc(raw_pred_for_mae, y)
    print(f"[anchor] Pearson(-raw mx, human)  = {raw_pear:.4f}")
    print(f"[anchor] Spearman(-raw mx, human) = {raw_spear:.4f}")
    print(f"[anchor] MAE / tier on raw mapped via mx_lin = {raw_mae:.2f} / {raw_tier:.1f}%  (raw is on [0,25], so MAE/tier need a [0,100] mapping)")

    # mx_lin
    lin = mx_lin(mx)
    lin_res = {
        "pearson": pear(lin, y), "spearman": spear(lin, y),
        "mae": mae(lin, y), "tier_acc": tier_acc(lin, y),
        "range_min": float(lin.min()), "range_max": float(lin.max()),
        "range_mean": float(lin.mean()),
    }
    print(f"[mx_lin]    ρ={lin_res['pearson']:.4f}  sp={lin_res['spearman']:.4f}  "
          f"tier={lin_res['tier_acc']:.1f}%  mae={lin_res['mae']:.2f}  range=[{lin_res['range_min']:.1f},{lin_res['range_max']:.1f}]")

    # mx_exp(τ=3)
    exp3 = mx_exp(mx, 3.0)
    exp_res = {
        "tau": 3.0,
        "pearson": pear(exp3, y), "spearman": spear(exp3, y),
        "mae": mae(exp3, y), "tier_acc": tier_acc(exp3, y),
        "range_min": float(exp3.min()), "range_max": float(exp3.max()),
        "range_mean": float(exp3.mean()),
    }
    print(f"[mx_exp τ=3] ρ={exp_res['pearson']:.4f}  sp={exp_res['spearman']:.4f}  "
          f"tier={exp_res['tier_acc']:.1f}%  mae={exp_res['mae']:.2f}  range=[{exp_res['range_min']:.1f},{exp_res['range_max']:.1f}]")

    results = {
        "n_segments": n,
        "raw_stats": raw_stats,
        "raw_anchor": {
            "pearson_negated_mx_vs_human": raw_pear,
            "spearman_negated_mx_vs_human": raw_spear,
            "mae_via_mx_lin_mapping": raw_mae,
            "tier_acc_via_mx_lin_mapping": raw_tier,
            "comment": "raw MetricX lives on [0,25] error-scale; MAE/tier need a [0,100] mapping to be defined, "
                       "and the canonical affine mapping is exactly mx_lin — so MAE/tier here are equal to mx_lin's.",
        },
        "mx_lin": lin_res,
        "mx_exp_tau3": exp_res,
        "note": "Additional exp τ values and higher-parameter shapes (sigmoid, piecewise) were "
                "explored separately and did not yield a meaningful gain over mx_lin under "
                "honest 5-fold CV; not shown here.",
        "constants": {"MX_MAX": MX_MAX, "SEED": SEED, "TIER_BAD": TIER_BAD, "TIER_GOOD": TIER_GOOD},
    }
    json.dump(results, open(OUT_JSON, "w"), indent=2)
    print(f"\n[write] {OUT_JSON}")

    # Save standalone PNG for paper §2.4.3
    xs = np.linspace(0, MX_MAX, 500)
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.plot(xs, raw_scaled(xs), label="raw MetricX-XXL  (anchor; −mx rescaled to [0,100])",
            color="#777", linewidth=1.5, linestyle=":")
    ax.plot(xs, mx_lin(xs), label="mx_lin = clip(1 − mx/25, 0, 1) · 100",
            color="#2b4a6b", linewidth=2.2)
    ax.plot(xs, mx_exp(xs, 3.0), label="mx_exp(τ = 3) = exp(−mx/3) · 100",
            color="#c89d2c", linewidth=2.2)
    ax.axhspan(85, 100, alpha=0.08, color="#2d7a3e")
    ax.axhspan(60, 85, alpha=0.08, color="#c89d2c")
    ax.axhspan(0, 60, alpha=0.08, color="#b04545")
    ax.set_xlabel("raw MetricX-XXL  (lower-is-better, error scale)")
    ax.set_ylabel("normalized score (0–100, higher-is-better)")
    ax.set_title("MetricX-XXL normalization shapes")
    ax.set_xlim(0, MX_MAX); ax.set_ylim(-2, 102)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=9, loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT_FIG, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"[write] {OUT_FIG}")

    b64_shapes = fig_shapes()

    def fmt(v, n=4):
        try: return f"{float(v):.{n}f}"
        except Exception: return str(v)

    def row(cells, cls=""):
        tds = "".join(f"<td>{c}</td>" for c in cells)
        return f'<tr class="{cls}">{tds}</tr>'

    rows = [
        row([
            "raw MetricX-XXL (anchor, −mx)",
            fmt(raw_pear), fmt(raw_spear),
            f"{fmt(raw_mae, 2)}<span class='aside'>*</span>",
            f"{raw_tier:.1f}%<span class='aside'>*</span>",
            "[0, 25] (error scale)",
        ]),
        row([
            "mx_lin = clip(1 − mx/25, 0, 1) · 100",
            fmt(lin_res["pearson"]), fmt(lin_res["spearman"]),
            fmt(lin_res["mae"], 2),
            f"{lin_res['tier_acc']:.1f}%",
            f"[{lin_res['range_min']:.1f}, {lin_res['range_max']:.1f}]",
        ], cls="winner"),
        row([
            "mx_exp(τ = 3) = exp(−mx/3) · 100",
            fmt(exp_res["pearson"]), fmt(exp_res["spearman"]),
            fmt(exp_res["mae"], 2),
            f"{exp_res['tier_acc']:.1f}%",
            f"[{exp_res['range_min']:.1f}, {exp_res['range_max']:.1f}]",
        ]),
    ]

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>MetricX-XXL normalization — empirical comparison</title>
<style>
  body {{ font-family: "Charter", "Georgia", "Times New Roman", serif; max-width: 1080px; margin: 32px auto; padding: 0 24px; color: #1a1a1a; line-height: 1.6; background: #fbf8f1; }}
  h1, h2 {{ font-family: -apple-system, "Helvetica Neue", sans-serif; color: #2b4a6b; }}
  h1 {{ border-bottom: 3px solid #2b4a6b; padding-bottom: 8px; }}
  h2 {{ margin-top: 36px; border-bottom: 1px solid #d9d2c2; padding-bottom: 4px; }}
  table {{ border-collapse: collapse; width: 100%; margin: 14px 0; font-size: 0.94rem; font-family: -apple-system, sans-serif; }}
  th, td {{ border-bottom: 1px solid #d9d2c2; padding: 7px 10px; text-align: left; vertical-align: top; }}
  th {{ background: #f1ece0; color: #2b4a6b; font-weight: 600; }}
  tr.winner {{ background: #e8f5e9; }}
  tr.winner td {{ font-weight: 600; }}
  code {{ background: #f1ece0; padding: 1px 5px; border-radius: 3px; font-size: 0.92em; }}
  .kpi {{ display: inline-block; background: #eef; border: 1px solid #ccd; padding: 6px 12px; margin: 4px 6px 4px 0; border-radius: 6px; font-family: -apple-system, sans-serif; font-size: 0.9rem; }}
  figure {{ text-align: center; margin: 22px 0; }}
  figure img {{ max-width: 100%; border: 1px solid #ddd; }}
  figcaption {{ font-size: 0.88rem; color: #555; margin-top: 6px; font-style: italic; }}
  .note {{ background: #fff4d6; border-left: 4px solid #c89d2c; padding: 12px 16px; margin: 18px 0; font-size: 0.95rem; }}
  span.aside {{ color: #999; font-size: 0.85em; }}
  ul.tight li {{ margin: 4px 0; }}
</style>
</head>
<body>
<h1>MetricX-XXL normalization — empirical comparison</h1>
<p>Dataset: <code>data/wmt25-all-segments-unified.csv</code>, n = <b>{n}</b> segments with both <code>metricx_hybrid_xxl</code> and <code>score</code> present.</p>

<h2>1. Question</h2>
<p>§2.4 of the paper presents two MetricX-XXL normalizations onto a unified [0, 100] higher-is-better scale, justified with prose. We check empirically: <strong>does either normalization preserve the linear signal already present in raw MetricX vs human score?</strong></p>

<p>Framing: raw MetricX correlates with human at Pearson ≈ {fmt(raw_pear)} / Spearman ≈ {fmt(raw_spear)}. A normalization onto [0, 100] is good if it does not throw this signal away. We are <em>not</em> fitting MetricX to humans — just checking how each shape carries the existing information.</p>

<h2>2. Anchor and dataset facts</h2>
<div>
  <div class="kpi">n = <b>{n}</b></div>
  <div class="kpi">Pearson(−raw mx, human) = <b>{fmt(raw_pear)}</b></div>
  <div class="kpi">Spearman(−raw mx, human) = <b>{fmt(raw_spear)}</b></div>
</div>
<p><b>MetricX-XXL distribution:</b> min = {fmt(raw_stats['min'], 3)}, q05 = {fmt(raw_stats['q05'], 2)}, q25 = {fmt(raw_stats['q25'], 2)}, median = {fmt(raw_stats['median'], 2)}, q75 = {fmt(raw_stats['q75'], 2)}, q95 = {fmt(raw_stats['q95'], 2)}, max = {fmt(raw_stats['max'], 3)}, mean = {fmt(raw_stats['mean'], 2)}, std = {fmt(raw_stats['std'], 2)}. Right-skewed; most segments in [{fmt(raw_stats['q25'], 1)}, {fmt(raw_stats['q75'], 1)}], rare tail to 25.</p>

<h2>3. Headline table</h2>
<table>
<thead><tr>
<th>Shape</th><th>Pearson</th><th>Spearman</th><th>MAE</th><th>Tier-acc</th><th>output range on dataset</th>
</tr></thead>
<tbody>
{''.join(rows)}
</tbody>
</table>
<p style="font-size:0.86rem;color:#666;"><span class="aside">*</span> Raw MetricX lives on a [0, 25] error scale, so MAE and tier-agreement against a [0, 100] human score are not defined for the raw form. The values reported in the anchor row are computed after the canonical affine remap to [0, 100] — which is exactly <code>mx_lin</code>. So the anchor's MAE/tier are by construction equal to <code>mx_lin</code>'s.</p>

<h2>4. Shapes overlaid</h2>
<figure>
  <img src="data:image/png;base64,{b64_shapes}" alt="normalization shapes">
  <figcaption>Three curves on x = raw MetricX-XXL ∈ [0, 25], y = normalized score ∈ [0, 100]. Shaded bands mark tier zones (red &lt; 60, yellow 60–85, green ≥ 85). The dotted grey line is raw MetricX shown as an affine remap onto [0, 100] just to share the y-axis with the other two curves (it is the same line as <code>mx_lin</code>).</figcaption>
</figure>

<h2>5. Reading the numbers</h2>
<ul class="tight">
<li><b>Spearman</b> is identical across all three shapes ({fmt(raw_spear)}). This is a mathematical identity: any monotonic transform preserves ranks, and Spearman is computed on ranks. Linear vs exp can never differ on Spearman.</li>
<li><b>Pearson</b>: <code>mx_lin</code> matches the raw anchor exactly ({fmt(lin_res['pearson'])} = {fmt(raw_pear)}), because <code>mx_lin</code> is an affine transform of <code>−mx</code> and Pearson is invariant to affine maps. <code>mx_exp(τ = 3)</code> drops Pearson to {fmt(exp_res['pearson'])} — about {abs(raw_pear - exp_res['pearson']):.3f} below the anchor. The nonlinear squashing in <code>mx_exp</code> reshapes the signal in a way that costs linear correlation against the human score, even though the rank information is preserved.</li>
<li><b>Tier-agreement</b> tells a stronger version of the same story: <code>mx_lin</code> covers the full [0, 100] band roughly evenly across the observed MetricX range, so segments fall into all three tier zones; <code>mx_exp(τ = 3)</code> collapses most of the corpus into the low end of the scale (output range mean ≈ {fmt(exp_res['range_mean'], 1)}), and tier-agreement drops accordingly.</li>
<li>This says <em>nothing</em> yet about how either shape behaves <strong>inside the AQI composite</strong>. That comparison happens later, once the composite is defined; the present check is single-metric only.</li>
</ul>

<div class="note">
<b>Other shapes we considered.</b> We also probed <code>exp(−mx/τ)</code> over a grid of τ and two higher-parameter shapes (a 2-parameter sigmoid and a 4-parameter piecewise-linear curve), each fit under honest 5-fold cross-validation. None of them gave a meaningful Pearson gain over <code>mx_lin</code> at the single-metric level: the exp curve only catches up to the linear shape when τ is large enough that it visually approaches the straight line, and the higher-parameter shapes added free parameters without robust improvement in CV. We therefore stick with the two canonical shapes above for the paper-facing discussion.
</div>

<p class="muted" style="margin-top:36px;font-size:0.85rem;color:#777;">
Source: <code>analysis/aqi_mx_normalization.py</code>. Numbers JSON: <code>analysis/results/aqi_mx_normalization.json</code>. Random seed = {SEED}.
</p>
</body>
</html>
"""
    OUT_HTML.write_text(html, encoding="utf-8")
    print(f"[write] {OUT_HTML}")


if __name__ == "__main__":
    main()
