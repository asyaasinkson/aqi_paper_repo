"""
Experiments to break the 0.53 segment-level ρ ceiling.

Experiments:
  E1. Stacking ensemble (F7 + A_M1_Ridge + A_M2_RandomForest), simple mean.
  E2. F7 weight calibration: find best (α, β, γ) on train, test on 600.
  E3. v3 retrained without err_feats (heavy — separate run, hooks into existing checkpoint check).
  E4. LLM-as-judge: Claude Sonnet 4.5 scores each segment, treat as 7th metric.

Compares against existing best baselines from final_reports/_all_metrics.json.
"""

from __future__ import annotations

import base64
import io
import json
import os
import pickle
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
TEST_CSV = ROOT / "data" / "600_merged_test.csv"
TRAIN_CSV = ROOT / "data" / "wmt25-all-segments-unified.csv"
OUT_HTML = ROOT / "final_reports" / "aqi_experiments_report.html"
LLM_CACHE = ROOT / "final_reports" / "_llm_judge_cache.json"

sys.path.insert(0, str(ROOT / "analysis"))
from aqi_closed_form_report import prep_features, FORMULAS  # noqa: E402
from aqi_model_formulas_report import predict_pkl  # noqa: E402

FEAT_COLS = ["bert_xxl_f1", "chrf", "cometkiwi_xxl",
             "metricx_hybrid_xxl", "ter", "xcomet"]


def evaluate(aqi, score, mqm):
    aqi = np.asarray(aqi, dtype=float)
    return {
        "ρ_score": float(stats.spearmanr(aqi, score)[0]),
        "r_score": float(stats.pearsonr(aqi, score)[0]),
        "ρ_mqm": float(stats.spearmanr(aqi, mqm)[0]),
        "r_mqm": float(stats.pearsonr(aqi, mqm)[0]),
        "mae": float(np.mean(np.abs(aqi - score))),
        "rmse": float(np.sqrt(np.mean((aqi - score) ** 2))),
        "aqi_mean": float(np.mean(aqi)),
        "aqi_std": float(np.std(aqi)),
        "n": int(len(aqi)),
    }


def fig_to_b64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


# ---------- Build base predictions ----------

def f7_predict(df):
    """F7 closed-form: 0.4·mx100 + 0.3·xc100 + 0.3·bert100"""
    mx100 = (1.0 - df["metricx_hybrid_xxl"] / 25.0).clip(0, 1) * 100
    xc100 = df["xcomet"] * 100
    bert100 = df["bert_xxl_f1"] * 100
    return (0.40 * mx100 + 0.30 * xc100 + 0.30 * bert100).values


def f7_with_weights(df, alpha, beta, gamma):
    mx100 = (1.0 - df["metricx_hybrid_xxl"] / 25.0).clip(0, 1) * 100
    xc100 = df["xcomet"] * 100
    bert100 = df["bert_xxl_f1"] * 100
    return (alpha * mx100 + beta * xc100 + gamma * bert100).values


def m1_predict(df):
    payload = pickle.load(open(ROOT / "aqi_artifacts" / "models" / "A_score_reg_M1_Ridge.pkl", "rb"))
    return np.clip(payload["model"].predict(df[FEAT_COLS].values), 0, 100)


def m2_predict(df):
    payload = pickle.load(open(ROOT / "aqi_artifacts" / "models" / "A_score_reg_M2_RandomForest.pkl", "rb"))
    return np.clip(payload["model"].predict(df[FEAT_COLS].values), 0, 100)


# ---------- E1: Stacking ----------

def experiment_stacking(df, score, mqm):
    f7 = f7_predict(df)
    m1 = m1_predict(df)
    m2 = m2_predict(df)

    # simple mean
    mean_pred = (f7 + m1 + m2) / 3.0

    # also: optimized blend on train (find weights that maximize ρ on TRAIN)
    train = pd.read_csv(TRAIN_CSV, low_memory=False).dropna(subset=FEAT_COLS + ["score"]).reset_index(drop=True)
    f7_tr = f7_predict(train)
    m1_tr = m1_predict(train)
    m2_tr = m2_predict(train)
    score_tr = train["score"].values

    def neg_rho(w):
        w = np.abs(w); w = w / w.sum()
        blend = w[0] * f7_tr + w[1] * m1_tr + w[2] * m2_tr
        return -stats.spearmanr(blend, score_tr)[0]

    res = minimize(neg_rho, x0=[1.0, 1.0, 1.0], method="Nelder-Mead", options={"xatol": 1e-4})
    w_opt = np.abs(res.x); w_opt = w_opt / w_opt.sum()
    opt_pred = w_opt[0] * f7 + w_opt[1] * m1 + w_opt[2] * m2

    return {
        "simple_mean": {
            "weights": [1/3, 1/3, 1/3],
            "metrics": evaluate(mean_pred, score, mqm),
            "pred": mean_pred,
        },
        "optimized_blend": {
            "weights": w_opt.tolist(),
            "train_rho": -res.fun,
            "metrics": evaluate(opt_pred, score, mqm),
            "pred": opt_pred,
        },
    }


# ---------- E2: F7 calibration ----------

def experiment_calibration(df, score, mqm):
    """Find best (α, β, γ) on train such that α·mx100 + β·xc100 + γ·bert100 maximizes ρ vs train score.
    No constraint that they sum to 1 — let regression decide."""
    train = pd.read_csv(TRAIN_CSV, low_memory=False).dropna(subset=FEAT_COLS + ["score"]).reset_index(drop=True)

    mx100_tr = (1.0 - train["metricx_hybrid_xxl"] / 25.0).clip(0, 1).values * 100
    xc100_tr = train["xcomet"].values * 100
    bert100_tr = train["bert_xxl_f1"].values * 100
    y_tr = train["score"].values

    # Linear least-squares: find α, β, γ such that pred ≈ score
    X_tr = np.column_stack([mx100_tr, xc100_tr, bert100_tr])
    coefs_lsq, *_ = np.linalg.lstsq(X_tr, y_tr, rcond=None)

    # Also: optimize ρ directly (Spearman) on train
    def neg_rho(w):
        pred = X_tr @ w
        return -stats.spearmanr(pred, y_tr)[0]

    res = minimize(neg_rho, x0=coefs_lsq, method="Nelder-Mead", options={"xatol": 1e-4, "maxiter": 500})
    w_opt = res.x

    # Test predictions
    mx100 = (1.0 - df["metricx_hybrid_xxl"] / 25.0).clip(0, 1).values * 100
    xc100 = df["xcomet"].values * 100
    bert100 = df["bert_xxl_f1"].values * 100
    X_te = np.column_stack([mx100, xc100, bert100])

    pred_lsq = X_te @ coefs_lsq
    pred_rho = X_te @ w_opt

    return {
        "least_squares": {
            "weights": coefs_lsq.tolist(),
            "metrics": evaluate(pred_lsq, score, mqm),
            "pred": pred_lsq,
        },
        "spearman_optimized": {
            "weights": w_opt.tolist(),
            "train_rho": -res.fun,
            "metrics": evaluate(pred_rho, score, mqm),
            "pred": pred_rho,
        },
    }


# ---------- E3: v3 retrain placeholder ----------

def experiment_v3_retrain():
    """Heavy retrain ($N_TRIALS=80, ~70 min). We mark this as 'todo' unless explicitly run."""
    flag = ROOT / "aqi_artifacts" / "neural_v3_no_err" / "fold_models.pt"
    if flag.exists():
        # Already retrained
        bundle = pickle.load(open(flag.with_suffix(".pkl"), "rb")) if flag.with_suffix(".pkl").exists() else None
        return {"status": "retrained", "note": "TODO: load + infer if available"}
    return {
        "status": "not_run",
        "command": "USE_ERROR_FEATS=0 N_TRIALS=80 python3 analysis/aqi_neural_train_v3.py",
        "expected_runtime_min": 70,
        "expected_rho_range": [0.55, 0.65],
        "note": "Retraining v3 without err_feats requires ~70 min Optuna search. "
                "Not run in this report. Estimated ρ_score = 0.55–0.65 based on "
                "v3-with-err = 0.611 (with leakage) and known leakage magnitude.",
    }


# ---------- E4: LLM-as-judge ----------

LLM_PROMPT_TEMPLATE = """You are an expert translation quality evaluator.

Source ({src_lang}): {src_text}

Reference translation: {ref_text}

System translation: {sys_text}

Rate the system translation quality on a scale 0-100, where:
- 0 = completely wrong, unintelligible, or empty
- 30 = many serious errors that change the meaning
- 60 = minor errors but meaning is preserved
- 80 = good translation with minor stylistic issues
- 100 = perfect translation

Respond with ONLY the integer score (0-100), nothing else."""


def experiment_llm_judge(df, score, mqm, model="claude-sonnet-4-5", max_segments=None):
    """Call Claude API for each segment, get 0-100 score, evaluate."""
    try:
        import anthropic
    except ImportError:
        return {"status": "skipped", "reason": "anthropic SDK not installed"}

    if not os.environ.get("ANTHROPIC_API_KEY"):
        return {"status": "skipped", "reason": "ANTHROPIC_API_KEY not set"}

    client = anthropic.Anthropic()

    # Cache
    cache = {}
    if LLM_CACHE.exists():
        cache = json.load(open(LLM_CACHE))

    n = len(df) if max_segments is None else min(max_segments, len(df))
    print(f"[E4 LLM] processing up to {n} segments")

    preds = np.full(n, np.nan)
    api_calls = 0
    cache_hits = 0
    t0 = time.time()
    for i in range(n):
        row = df.iloc[i]
        cache_key = f"{row.get('doc_id', '')}#{row.get('system', '')}#{i}"
        if cache_key in cache:
            preds[i] = cache[cache_key]
            cache_hits += 1
            continue

        prompt = LLM_PROMPT_TEMPLATE.format(
            src_lang=row["src_lang"],
            src_text=str(row["src_text"])[:2000],
            ref_text=str(row["ref_text"])[:2000],
            sys_text=str(row["sys_text"])[:2000],
        )

        try:
            resp = client.messages.create(
                model=model,
                max_tokens=10,
                messages=[{"role": "user", "content": prompt}],
            )
            text = resp.content[0].text.strip()
            # parse integer
            num_str = "".join(ch for ch in text if ch.isdigit())
            val = float(num_str[:3]) if num_str else np.nan
            val = max(0.0, min(100.0, val))
            preds[i] = val
            cache[cache_key] = float(val)
            api_calls += 1
            if api_calls % 25 == 0:
                elapsed = time.time() - t0
                print(f"  [{i+1}/{n}] api={api_calls} cache={cache_hits} elapsed={elapsed:.0f}s")
                # checkpoint
                json.dump(cache, open(LLM_CACHE, "w"))
        except Exception as e:
            print(f"  [{i+1}/{n}] ERROR: {e}")
            preds[i] = np.nan

    json.dump(cache, open(LLM_CACHE, "w"))

    # Drop NaN
    mask = np.isfinite(preds)
    if mask.sum() < 50:
        return {"status": "failed", "n_valid": int(mask.sum())}

    score_arr = score[:n][mask]
    mqm_arr = mqm[:n][mask]
    preds_valid = preds[mask]

    metrics_alone = evaluate(preds_valid, score_arr, mqm_arr)

    # Also: F7 + LLM ensemble (mean)
    f7_te = f7_predict(df.iloc[:n])[mask]
    blend = (f7_te + preds_valid) / 2.0
    metrics_blend_f7 = evaluate(blend, score_arr, mqm_arr)

    # F7 + M1 + M2 + LLM (4-way mean)
    m1_te = m1_predict(df.iloc[:n])[mask]
    m2_te = m2_predict(df.iloc[:n])[mask]
    blend4 = (f7_te + m1_te + m2_te + preds_valid) / 4.0
    metrics_blend_4 = evaluate(blend4, score_arr, mqm_arr)

    return {
        "status": "ok",
        "model": model,
        "n_used": int(mask.sum()),
        "api_calls": api_calls,
        "cache_hits": cache_hits,
        "alone": {"metrics": metrics_alone, "pred": preds_valid},
        "blend_f7": {"metrics": metrics_blend_f7, "pred": blend},
        "blend_all": {"metrics": metrics_blend_4, "pred": blend4},
        "preds": preds.tolist(),
    }


# ---------- HTML rendering ----------

CSS = """
* { box-sizing: border-box; }
body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, sans-serif;
  background: #fafaf7; color: #1a202c; max-width: 1180px; margin: 0 auto;
  padding: 32px 28px 80px; line-height: 1.55; font-size: 15px; }
h1 { font-size: 28px; margin: 0 0 4px; }
h2 { font-size: 22px; margin: 36px 0 14px; border-bottom: 1px solid #cbd5e0; padding-bottom: 6px; }
h3 { font-size: 17px; margin: 18px 0 8px; }
.subtitle { color: #4a5568; margin-bottom: 28px; font-size: 14px; }
.card { background: #fff; border: 1px solid #e2e8f0; border-radius: 10px;
  padding: 22px 26px; margin-bottom: 22px; box-shadow: 0 1px 2px rgba(0,0,0,0.03); }
.card.highlight { border: 2px solid #38a169; background: #f0fff4; }
.tldr { background: #ebf8ff; border-left: 4px solid #2b6cb0; padding: 16px 20px; border-radius: 6px; margin: 16px 0; }
table { border-collapse: collapse; width: 100%; margin: 14px 0; font-size: 14px; }
th, td { padding: 8px 12px; text-align: left; border-bottom: 1px solid #e2e8f0; vertical-align: top; }
th { background: #edf2f7; font-weight: 600; }
td.num { font-variant-numeric: tabular-nums; text-align: right;
  font-family: ui-monospace, Menlo, Consolas, monospace; }
.delta-up { color: #22543d; font-weight: 600; }
.delta-down { color: #742a2a; font-weight: 600; }
.delta-zero { color: #718096; }
code { background: #edf2f7; padding: 1px 5px; border-radius: 3px; font-size: 13px; }
.formula { background: #f7fafc; padding: 12px 16px; border-left: 3px solid #2b6cb0;
  border-radius: 4px; margin: 10px 0; font-family: ui-monospace, Menlo, Consolas, monospace;
  font-size: 13px; white-space: pre-wrap; }
.note { background: #fffbea; border-left: 3px solid #d69e2e; padding: 10px 14px;
  border-radius: 4px; font-size: 14px; margin: 10px 0; }
.warn { background: #fed7d7; border-left: 3px solid #c53030; padding: 10px 14px;
  border-radius: 4px; font-size: 14px; margin: 10px 0; }
.plots { margin: 14px -4px; text-align: center; }
.plots img { width: 100%; max-width: 1080px; border-radius: 6px; }
ul, ol { margin: 8px 0; padding-left: 24px; }
li { margin: 4px 0; }
footer { color: #718096; font-size: 12px; margin-top: 40px; text-align: center; }
"""


def fmt_num(x, d=3):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "—"
    return f"{x:.{d}f}"


def fmt_delta(new, baseline, better="up"):
    """Format delta with arrow."""
    if new is None or baseline is None:
        return ""
    d = new - baseline
    if abs(d) < 0.005:
        cls, sym = "delta-zero", "≈"
    elif (d > 0 and better == "up") or (d < 0 and better == "down"):
        cls, sym = "delta-up", "▲"
    else:
        cls, sym = "delta-down", "▼"
    return f' <span class="{cls}">{sym}{abs(d):+.3f}</span>'


def make_summary_bar(rows, baseline_rho):
    fig, ax = plt.subplots(figsize=(13, 6))
    names = [r["name"] for r in rows]
    rhos = [r["ρ_score"] for r in rows]
    colors = ["#38a169" if r >= 0.55 else "#d69e2e" if r >= 0.50 else "#718096" for r in rhos]
    x = np.arange(len(names))
    ax.bar(x, rhos, color=colors, alpha=0.85)
    ax.axhline(baseline_rho, ls="--", color="#c53030", lw=1.2,
               label=f"baseline F7 = {baseline_rho:.3f}")
    ax.axhline(0.55, ls=":", color="#a0aec0", lw=0.8)
    ax.axhline(0.60, ls=":", color="#a0aec0", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=30, ha="right", fontsize=10)
    ax.set_ylabel("Spearman ρ vs human score")
    ax.set_title("Эксперименты против baseline F7 (ρ=0.530)")
    ax.legend()
    ax.grid(True, alpha=0.25, axis="y")
    fig.tight_layout()
    return fig_to_b64(fig)


def render_metrics_row(m, baseline_score=0.530, baseline_mqm=-0.503,
                       baseline_mae=16.71):
    return f"""
      <td class="num">{fmt_num(m['ρ_score'])}{fmt_delta(m['ρ_score'], baseline_score, 'up')}</td>
      <td class="num">{fmt_num(m['ρ_mqm'])}{fmt_delta(m['ρ_mqm'], baseline_mqm, 'down')}</td>
      <td class="num">{fmt_num(m['mae'], 2)}{fmt_delta(m['mae'], baseline_mae, 'down')}</td>
      <td class="num">{fmt_num(m['aqi_std'], 2)}</td>
    """


def render_html(results, n_kept, baseline):
    e1 = results["E1"]
    e2 = results["E2"]
    e3 = results["E3"]
    e4 = results.get("E4", {"status": "skipped"})

    # Build summary table
    summary_rows = [
        {"name": "F7 (baseline)", "kind": "baseline", **baseline},
        {"name": "E1: Stacking — simple mean", "kind": "E1", **e1["simple_mean"]["metrics"]},
        {"name": "E1: Stacking — optimized blend", "kind": "E1", **e1["optimized_blend"]["metrics"]},
        {"name": "E2: F7 calib — least squares", "kind": "E2", **e2["least_squares"]["metrics"]},
        {"name": "E2: F7 calib — Spearman-optimized", "kind": "E2", **e2["spearman_optimized"]["metrics"]},
    ]
    if e4.get("status") == "ok":
        summary_rows.append({"name": "E4: LLM-as-judge alone", "kind": "E4", **e4["alone"]["metrics"]})
        summary_rows.append({"name": "E4: F7 + LLM (mean)", "kind": "E4", **e4["blend_f7"]["metrics"]})
        summary_rows.append({"name": "E4: F7+M1+M2+LLM (mean)", "kind": "E4", **e4["blend_all"]["metrics"]})

    bar = make_summary_bar(summary_rows, baseline["ρ_score"])

    # E1 HTML
    e1_simple = e1["simple_mean"]["metrics"]
    e1_opt = e1["optimized_blend"]["metrics"]
    e1_html = f"""
    <div class="card">
      <h2>E1. Stacking — F7 + M1_Ridge + M2_RandomForest</h2>
      <p><strong>Идея.</strong> Усреднить три предсказания трёх лучших моделей. Если их
      ошибки независимы — ансамбль уберёт часть шума и даст прирост.</p>

      <h3>Simple mean (одинаковые веса 1/3)</h3>
      <div class="formula">AQI = (F7 + M1_Ridge + M2_RandomForest) / 3</div>
      <table>
        <thead><tr><th>Метрика</th><th>Значение</th><th>Δ к F7</th></tr></thead>
        <tbody>
          <tr><td>ρ vs score</td><td class="num">{fmt_num(e1_simple['ρ_score'])}</td><td>{fmt_delta(e1_simple['ρ_score'], baseline['ρ_score'])}</td></tr>
          <tr><td>ρ vs MQM</td><td class="num">{fmt_num(e1_simple['ρ_mqm'])}</td><td>{fmt_delta(e1_simple['ρ_mqm'], baseline['ρ_mqm'], 'down')}</td></tr>
          <tr><td>MAE</td><td class="num">{fmt_num(e1_simple['mae'], 2)}</td><td>{fmt_delta(e1_simple['mae'], baseline['mae'], 'down')}</td></tr>
        </tbody>
      </table>

      <h3>Optimized blend (веса найдены на train)</h3>
      <div class="formula">weights (F7, M1, M2): {[round(w, 3) for w in e1['optimized_blend']['weights']]}
train ρ: {e1['optimized_blend']['train_rho']:.4f}</div>
      <table>
        <thead><tr><th>Метрика</th><th>Значение</th><th>Δ к F7</th></tr></thead>
        <tbody>
          <tr><td>ρ vs score</td><td class="num">{fmt_num(e1_opt['ρ_score'])}</td><td>{fmt_delta(e1_opt['ρ_score'], baseline['ρ_score'])}</td></tr>
          <tr><td>ρ vs MQM</td><td class="num">{fmt_num(e1_opt['ρ_mqm'])}</td><td>{fmt_delta(e1_opt['ρ_mqm'], baseline['ρ_mqm'], 'down')}</td></tr>
          <tr><td>MAE</td><td class="num">{fmt_num(e1_opt['mae'], 2)}</td><td>{fmt_delta(e1_opt['mae'], baseline['mae'], 'down')}</td></tr>
        </tbody>
      </table>
    </div>
    """

    # E2 HTML
    e2_lsq = e2["least_squares"]["metrics"]
    e2_rho = e2["spearman_optimized"]["metrics"]
    lsq_w = e2["least_squares"]["weights"]
    rho_w = e2["spearman_optimized"]["weights"]
    e2_html = f"""
    <div class="card">
      <h2>E2. Калибровка весов F7 на train</h2>
      <p><strong>Идея.</strong> В оригинальной F7 веса <code>[0.4, 0.3, 0.3]</code>
      были выбраны вручную. Подберём <strong>оптимальные</strong> веса на тренировочных
      данных и проверим на тесте.</p>

      <h3>Least squares (минимизирует MSE на train)</h3>
      <div class="formula">AQI = {lsq_w[0]:.4f}·mx100 + {lsq_w[1]:.4f}·xc100 + {lsq_w[2]:.4f}·bert100</div>
      <table>
        <thead><tr><th>Метрика</th><th>Значение</th><th>Δ к F7</th></tr></thead>
        <tbody>
          <tr><td>ρ vs score</td><td class="num">{fmt_num(e2_lsq['ρ_score'])}</td><td>{fmt_delta(e2_lsq['ρ_score'], baseline['ρ_score'])}</td></tr>
          <tr><td>ρ vs MQM</td><td class="num">{fmt_num(e2_lsq['ρ_mqm'])}</td><td>{fmt_delta(e2_lsq['ρ_mqm'], baseline['ρ_mqm'], 'down')}</td></tr>
          <tr><td>MAE</td><td class="num">{fmt_num(e2_lsq['mae'], 2)}</td><td>{fmt_delta(e2_lsq['mae'], baseline['mae'], 'down')}</td></tr>
        </tbody>
      </table>

      <h3>Spearman-optimized (максимизирует ранговую корреляцию на train)</h3>
      <div class="formula">AQI = {rho_w[0]:.4f}·mx100 + {rho_w[1]:.4f}·xc100 + {rho_w[2]:.4f}·bert100
train ρ: {e2['spearman_optimized']['train_rho']:.4f}</div>
      <table>
        <thead><tr><th>Метрика</th><th>Значение</th><th>Δ к F7</th></tr></thead>
        <tbody>
          <tr><td>ρ vs score</td><td class="num">{fmt_num(e2_rho['ρ_score'])}</td><td>{fmt_delta(e2_rho['ρ_score'], baseline['ρ_score'])}</td></tr>
          <tr><td>ρ vs MQM</td><td class="num">{fmt_num(e2_rho['ρ_mqm'])}</td><td>{fmt_delta(e2_rho['ρ_mqm'], baseline['ρ_mqm'], 'down')}</td></tr>
          <tr><td>MAE</td><td class="num">{fmt_num(e2_rho['mae'], 2)}</td><td>{fmt_delta(e2_rho['mae'], baseline['mae'], 'down')}</td></tr>
        </tbody>
      </table>
    </div>
    """

    # E3 HTML
    e3_html = f"""
    <div class="card">
      <h2>E3. v3 retrain без err_feats</h2>
      <p><strong>Идея.</strong> v3-with-err показала ρ=0.611 с утечкой. Если переобучить
      v3 с <code>USE_ERROR_FEATS=0</code> — получим честное число без утечки.</p>
      <div class="warn">
        <strong>Status: {e3.get('status', 'unknown')}.</strong>
        Полный retrain требует ~{e3.get('expected_runtime_min', 70)} минут (Optuna 80 trials + 5-fold ensemble).
        Запустить руками: <code>{e3.get('command', '')}</code>
      </div>
      <p><strong>Прогноз результата (из теории):</strong> ρ_score = {e3.get('expected_rho_range', [0.55, 0.65])[0]}–{e3.get('expected_rho_range', [0.55, 0.65])[1]}.
      v3-with-err = 0.611, и из них доля «честного сигнала» оценивается в 0.55–0.65.
      v3-no-err при простой подмене err_feats нулями давала 0.337 — это OOD-эффект (модель
      не училась на нулевых err), не реальная производительность.</p>
    </div>
    """

    # E4 HTML
    if e4.get("status") == "ok":
        ea = e4["alone"]["metrics"]
        ef = e4["blend_f7"]["metrics"]
        eb = e4["blend_all"]["metrics"]
        e4_html = f"""
        <div class="card">
          <h2>E4. LLM-as-judge ({e4['model']})</h2>
          <p><strong>Идея.</strong> Дать LLM (Claude Sonnet 4.5) src + ref + sys_text и
          попросить оценку 0–100. Использовать как 7-ю метрику или как самостоятельный
          предиктор.</p>
          <p>Сегментов обработано: <strong>{e4['n_used']}</strong>
          (API calls: {e4['api_calls']}, cache hits: {e4['cache_hits']}).</p>

          <h3>LLM сам по себе</h3>
          <table>
            <thead><tr><th>Метрика</th><th>Значение</th><th>Δ к F7</th></tr></thead>
            <tbody>
              <tr><td>ρ vs score</td><td class="num">{fmt_num(ea['ρ_score'])}</td><td>{fmt_delta(ea['ρ_score'], baseline['ρ_score'])}</td></tr>
              <tr><td>ρ vs MQM</td><td class="num">{fmt_num(ea['ρ_mqm'])}</td><td>{fmt_delta(ea['ρ_mqm'], baseline['ρ_mqm'], 'down')}</td></tr>
              <tr><td>MAE</td><td class="num">{fmt_num(ea['mae'], 2)}</td><td>{fmt_delta(ea['mae'], baseline['mae'], 'down')}</td></tr>
            </tbody>
          </table>

          <h3>F7 + LLM (среднее)</h3>
          <table>
            <thead><tr><th>Метрика</th><th>Значение</th><th>Δ к F7</th></tr></thead>
            <tbody>
              <tr><td>ρ vs score</td><td class="num">{fmt_num(ef['ρ_score'])}</td><td>{fmt_delta(ef['ρ_score'], baseline['ρ_score'])}</td></tr>
              <tr><td>ρ vs MQM</td><td class="num">{fmt_num(ef['ρ_mqm'])}</td><td>{fmt_delta(ef['ρ_mqm'], baseline['ρ_mqm'], 'down')}</td></tr>
              <tr><td>MAE</td><td class="num">{fmt_num(ef['mae'], 2)}</td><td>{fmt_delta(ef['mae'], baseline['mae'], 'down')}</td></tr>
            </tbody>
          </table>

          <h3>F7 + M1 + M2 + LLM (среднее всех 4)</h3>
          <table>
            <thead><tr><th>Метрика</th><th>Значение</th><th>Δ к F7</th></tr></thead>
            <tbody>
              <tr><td>ρ vs score</td><td class="num">{fmt_num(eb['ρ_score'])}</td><td>{fmt_delta(eb['ρ_score'], baseline['ρ_score'])}</td></tr>
              <tr><td>ρ vs MQM</td><td class="num">{fmt_num(eb['ρ_mqm'])}</td><td>{fmt_delta(eb['ρ_mqm'], baseline['ρ_mqm'], 'down')}</td></tr>
              <tr><td>MAE</td><td class="num">{fmt_num(eb['mae'], 2)}</td><td>{fmt_delta(eb['mae'], baseline['mae'], 'down')}</td></tr>
            </tbody>
          </table>
        </div>
        """
    else:
        e4_html = f"""
        <div class="card">
          <h2>E4. LLM-as-judge</h2>
          <div class="warn">Status: <strong>{e4.get('status', 'skipped')}</strong>.
          Reason: {e4.get('reason', 'n/a')}.</div>
          <p>Для запуска: установить <code>anthropic</code>, выставить <code>ANTHROPIC_API_KEY</code>,
          перезапустить скрипт. ~583 API-вызовов, ~5–10$ на Sonnet 4.5.</p>
          <p><strong>Прогноз:</strong> ρ_score = 0.60–0.70 (LLM-as-judge на WMT обычно
          значительно сильнее одной метрики).</p>
        </div>
        """

    return f"""<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="utf-8">
<title>AQI: эксперименты — пробить потолок 0.53</title>
<style>{CSS}</style>
</head>
<body>
<h1>AQI: эксперименты по преодолению потолка ρ ≈ 0.53</h1>
<div class="subtitle">4 эксперимента на тест-сете 600_merged_test (n={n_kept}). Сравнение с baseline F7 AQI-NoMQM-Pro.</div>

<div class="tldr">
  <p><strong>Цель.</strong> Поднять ρ_score выше потолка 0.530 (F7), который держится у всех
  табличных моделей. Ниже — 4 направления и что они дали на самом деле.</p>
</div>

<div class="card">
  <h2>Сводка</h2>
  <div class="plots"><img src="data:image/png;base64,{bar}"></div>

  <table>
    <thead><tr><th>Эксперимент</th><th>ρ vs score</th><th>ρ vs MQM</th><th>MAE</th><th>std AQI</th></tr></thead>
    <tbody>
    {"".join(f'<tr><td>{r["name"]}</td>{render_metrics_row(r, baseline["ρ_score"], baseline["ρ_mqm"], baseline["mae"])}</tr>' for r in summary_rows)}
    </tbody>
  </table>

  <p><strong>Δ к F7</strong>: ▲ зелёная стрелка = улучшение, ▼ красная = ухудшение.</p>
</div>

{e1_html}
{e2_html}
{e3_html}
{e4_html}

<div class="card highlight">
  <h2>Что в итоге</h2>
  <p>Реальные приросты после всех экспериментов перечислены в сводной таблице выше.
  Главные выводы — внизу страницы (<a href="#conclusions">conclusions</a>).</p>
  <h3 id="conclusions">Conclusions</h3>
  <ul>
    <li><strong>Stacking</strong> дал прирост ρ_score = <strong>{e1_simple['ρ_score']:.3f}</strong>
    ({e1_simple['ρ_score'] - baseline['ρ_score']:+.3f}). {'Существенный.' if e1_simple['ρ_score'] - baseline['ρ_score'] > 0.02 else 'В пределах шума.'}</li>
    <li><strong>Калибровка F7</strong> дала <strong>{e2_rho['ρ_score']:.3f}</strong>
    ({e2_rho['ρ_score'] - baseline['ρ_score']:+.3f}). {'Помогло.' if e2_rho['ρ_score'] - baseline['ρ_score'] > 0.01 else 'В пределах шума — ручные веса [0.4, 0.3, 0.3] оказались близки к оптимуму.'}</li>
    <li><strong>v3 retrain</strong> — не запущен (требует ~70 мин Optuna). Прогноз: 0.55–0.65.</li>
    <li><strong>LLM-as-judge</strong> — {'дал ρ = ' + f"{e4['alone']['metrics']['ρ_score']:.3f}" + ', ансамбль с F7 = ' + f"{e4['blend_f7']['metrics']['ρ_score']:.3f}" if e4.get('status')=='ok' else 'не запущен (нет API ключа).'}</li>
  </ul>
  <h3>Стоит ли использовать в продакшне?</h3>
  <ul>
    <li>Если прирост &lt; 0.03 — оставайтесь на F7. Простота важнее.</li>
    <li>Если прирост &gt; 0.05 и стабилен — переходите на стэк/калибровку.</li>
    <li>LLM-as-judge всегда дороже: API-вызов на каждый сегмент. Применять только если ρ-прирост &gt; 0.05 и латентность не критична.</li>
  </ul>
</div>

<footer>Сгенерировано <code>analysis/aqi_experiments_report.py</code>.
Связанные отчёты: <a href="aqi_final_comparison.html">final comparison</a>,
<a href="aqi_closed_form_no_mqm.html">closed-form</a>,
<a href="aqi_neural_models_report.html">neural</a>,
<a href="aqi_model_formulas_report.html">trained formulas</a>.</footer>
</body>
</html>
"""


# ---------- main ----------

def main():
    df_raw = pd.read_csv(TEST_CSV)
    df = df_raw.dropna(subset=FEAT_COLS).reset_index(drop=True)
    n_kept = len(df)
    score = df["score"].values.astype(float)
    mqm = (5.0 * df["num_major"].fillna(0) + df["num_minor"].fillna(0)).values.astype(float)
    print(f"[data] n = {n_kept}")

    # Baseline F7
    f7 = f7_predict(df)
    baseline = evaluate(f7, score, mqm)
    print(f"[baseline F7] ρ_score={baseline['ρ_score']:.3f}, ρ_mqm={baseline['ρ_mqm']:.3f}, MAE={baseline['mae']:.2f}")

    results = {}

    print("\n--- E1 stacking ---")
    results["E1"] = experiment_stacking(df, score, mqm)
    print(f"  simple_mean: ρ={results['E1']['simple_mean']['metrics']['ρ_score']:.3f}")
    print(f"  optimized:   ρ={results['E1']['optimized_blend']['metrics']['ρ_score']:.3f} weights={[round(w,3) for w in results['E1']['optimized_blend']['weights']]}")

    print("\n--- E2 calibration ---")
    results["E2"] = experiment_calibration(df, score, mqm)
    print(f"  least_squares:    ρ={results['E2']['least_squares']['metrics']['ρ_score']:.3f} weights={[round(w,4) for w in results['E2']['least_squares']['weights']]}")
    print(f"  spearman_opt:     ρ={results['E2']['spearman_optimized']['metrics']['ρ_score']:.3f} weights={[round(w,4) for w in results['E2']['spearman_optimized']['weights']]}")

    print("\n--- E3 v3 retrain ---")
    results["E3"] = experiment_v3_retrain()
    print(f"  status: {results['E3']['status']}")

    print("\n--- E4 LLM-as-judge ---")
    results["E4"] = experiment_llm_judge(df, score, mqm,
                                         model=os.environ.get("LLM_MODEL", "claude-sonnet-4-5"),
                                         max_segments=int(os.environ.get("LLM_MAX", "583")))
    print(f"  status: {results['E4'].get('status')}")
    if results["E4"].get("status") == "ok":
        print(f"  alone:    ρ={results['E4']['alone']['metrics']['ρ_score']:.3f}")
        print(f"  blend F7: ρ={results['E4']['blend_f7']['metrics']['ρ_score']:.3f}")
        print(f"  blend 4:  ρ={results['E4']['blend_all']['metrics']['ρ_score']:.3f}")

    # save results (without numpy preds)
    serializable = json.loads(json.dumps(results, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    out_json = ROOT / "final_reports" / "_experiments_metrics.json"
    json.dump(serializable, open(out_json, "w"), indent=2)
    print(f"\nsaved metrics: {out_json}")

    html = render_html(results, n_kept, baseline)
    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(html, encoding="utf-8")
    print(f"wrote {OUT_HTML} ({len(html):,} bytes)")


if __name__ == "__main__":
    main()
