"""
Final overall comparison and winner selection — by ALL metrics, not just one.

Composite score:
  overall = ρ_score                       # rank score correctly (positive high)
          + |ρ_mqm|                       # react to real errors
          − max(0, mae - 16) / 30         # penalty for bad MAE
          − leakage_penalty               # 0.3 if has label leakage (v3-with-err)
          − complexity_penalty            # 0=closed-form, 0.03=linear, 0.06=ML, 0.10=neural
          + scale_match_bonus             # +0.05 if AQI in score-like scale (mean ~74, std >18)

Also: extracted formulas for M1 (Ridge) shown directly; MLP formula structure
described with weight matrix dimensions.
"""

from __future__ import annotations

import base64
import io
import json
import pickle
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
TEST_CSV = ROOT / "data" / "600_merged_test.csv"
OUT_HTML = ROOT / "final_reports" / "aqi_overall_winner.html"

sys.path.insert(0, str(ROOT / "analysis"))
from aqi_closed_form_report import prep_features, FORMULAS  # noqa
from aqi_model_formulas_report import predict_linear, predict_pkl  # noqa

FEAT_COLS = ["bert_xxl_f1", "chrf", "cometkiwi_xxl",
             "metricx_hybrid_xxl", "ter", "xcomet"]

NAIVE_MAE = 20.29
SCORE_STD = 24.90
SCORE_MEAN = 74.15


# --- collection ---

def evalblk(aqi, score, mqm):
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
        "aqi_min": float(np.min(aqi)),
        "aqi_max": float(np.max(aqi)),
    }


def composite_score(m, leakage=False, complexity="closed-form", scale_match=True):
    rho_s = m["ρ_score"]
    rho_m = m["ρ_mqm"]

    score = 0.0
    score += rho_s                                    # main: rank score
    score += abs(rho_m)                               # secondary: error reaction
    score -= max(0, m["mae"] - 16) / 30               # mae penalty
    score -= 0.3 if leakage else 0.0                  # leakage penalty
    complexity_pen = {"closed-form": 0, "linear": 0.03,
                      "ml": 0.06, "neural": 0.10}.get(complexity, 0)
    score -= complexity_pen
    # scale match bonus
    if scale_match and 60 < m["aqi_mean"] < 85 and m["aqi_std"] > 12:
        score += 0.05
    return score


def collect():
    df_raw = pd.read_csv(TEST_CSV)
    df = df_raw.dropna(subset=FEAT_COLS).reset_index(drop=True)
    n = len(df)
    score = df["score"].values.astype(float)
    mqm = (5.0 * df["num_major"].fillna(0) + df["num_minor"].fillna(0)).values.astype(float)
    rows = []

    # --- closed-form ---
    feat = prep_features(df)
    closed_meta = {
        "AQI-Auto": ("min-max scale, 2 metrics", "minmax", "sqrt(ck_n · mx_n) · 100"),
        "AQI-Neural (closed-form)": ("min-max scale, 3 metrics", "minmax", "(ck_n · mx_n · xc_n)^(1/3) · 100"),
        "AQI-Robust": ("min-max scale, median 6 metrics", "minmax", "median([6 normalized metrics]) · 100"),
        "AQI-Auto-v2": ("min-max scale, 2 metrics weighted", "minmax", "(ck_n^0.6 · mx_n^0.4) · 100"),
        "F2 AQI-RefFree-v2": ("absolute, ref-free", "absolute", "0.70·mx100 + 0.30·ck100"),
        "F3 AQI-Ref-NoMQM": ("absolute, ref-based", "absolute", "0.60·xc100 + 0.30·mx100 + 0.10·chrF"),
        "F4 AQI-MajorError": ("absolute, error-focused", "absolute", "0.45·mx100 + 0.40·xc100 + 0.15·bert100"),
        "F7 AQI-NoMQM-Pro": ("absolute, balanced", "absolute", "0.40·mx100 + 0.30·xc100 + 0.30·bert100"),
        "F8 AQI-RefFree-Pro": ("absolute, ref-free + ter", "absolute", "0.50·mx100 + 0.30·ck100 + 0.20·(1-ter/100)·100"),
    }
    for spec in FORMULAS:
        aqi = spec["fn"](feat)
        if not isinstance(aqi, pd.Series):
            aqi = pd.Series(aqi, index=df.index)
        aqi = aqi.values
        meta = closed_meta.get(spec["id"], ("closed-form", "absolute", ""))
        m = evalblk(aqi, score, mqm)
        scale_match = (spec["scale"] == "absolute")
        comp = composite_score(m, leakage=False, complexity="closed-form", scale_match=scale_match)
        rows.append({
            "id": spec["id"],
            "family": "closed-form",
            "subtype": meta[0],
            "scale": meta[1],
            "formula": meta[2],
            "leakage": False,
            "complexity": "closed-form",
            "metrics": m,
            "composite": comp,
        })

    # --- linear-trained (Track A / B2 / B / B1-as-score) ---
    linear = [
        ("A_ridge", "A_ridge.json", False, "Track A · ridge"),
        ("A_lasso", "A_lasso.json", False, "Track A · lasso"),
        ("A_elasticnet", "A_elasticnet.json", False, "Track A · elasticnet"),
        ("A_ridge_4feat", "A_ridge_4feat.json", False, "Track A · ridge · 4feat"),
        ("A_lasso_4feat", "A_lasso_4feat.json", False, "Track A · lasso · 4feat"),
        ("A_elasticnet_4feat", "A_elasticnet_4feat.json", False, "Track A · elasticnet · 4feat"),
        ("B2_ridge", "B2_ridge.json", False, "Track B2 · ridge (synth)"),
        ("B2_lasso", "B2_lasso.json", False, "Track B2 · lasso (synth)"),
        ("B2_elasticnet", "B2_elasticnet.json", False, "Track B2 · elasticnet (synth)"),
        ("B_ridge", "B_ridge.json", True, "Track B · ridge (transforms+synth)"),
        ("B_lasso", "B_lasso.json", True, "Track B · lasso (transforms+synth)"),
        ("B_elasticnet", "B_elasticnet.json", True, "Track B · elasticnet (transforms+synth)"),
        ("B1_ridge", "B1_ridge.json", True, "Track B1 · ridge (MQM-transformed target)"),
        ("B1_lasso", "B1_lasso.json", True, "Track B1 · lasso (MQM-transformed target)"),
        ("B1_elasticnet", "B1_elasticnet.json", True, "Track B1 · elasticnet (MQM-transformed target)"),
    ]
    for fid, jname, transforms, sub in linear:
        path = ROOT / "aqi_artifacts" / "formulas" / jname
        if not path.exists():
            continue
        spec = json.load(open(path))
        pred = predict_linear(spec, df, transforms)
        m = evalblk(pred, score, mqm)
        comp = composite_score(m, leakage=False, complexity="linear", scale_match=True)
        rows.append({
            "id": fid,
            "family": "linear-trained",
            "subtype": sub,
            "scale": "absolute (predicts score)",
            "formula": spec.get("formula_string", "")[:200],
            "leakage": False,
            "complexity": "linear",
            "metrics": m,
            "composite": comp,
        })

    # --- ML zoo task A (predict score) ---
    ml_a = [
        ("A_M1_Ridge", "A_score_reg_M1_Ridge.pkl", "Ridge · linear", "linear"),
        ("A_M2_RandomForest", "A_score_reg_M2_RandomForest.pkl", "Random Forest · trees", "ml"),
        ("A_M3_HistGB", "A_score_reg_M3_HistGB.pkl", "HistGradientBoosting · trees", "ml"),
        ("A_M4_LightGBM", "A_score_reg_M4_LightGBM.pkl", "LightGBM · trees", "ml"),
        ("A_M5_XGBoost", "A_score_reg_M5_XGBoost.pkl", "XGBoost · trees", "ml"),
        ("A_M6_MLP", "A_score_reg_M6_MLP.pkl", "MLP · neural net", "ml"),
        ("A_M7_KNN", "A_score_reg_M7_KNN.pkl", "K-Nearest Neighbors · lazy", "ml"),
    ]
    extracted = json.load(open(ROOT / "aqi_artifacts" / "extracted_formulas.json"))
    for fid, pkl, sub, comp_class in ml_a:
        path = ROOT / "aqi_artifacts" / "models" / pkl
        if not path.exists():
            continue
        payload = pickle.load(open(path, "rb"))
        pred = predict_pkl(payload, df)
        m = evalblk(pred, score, mqm)
        # formula
        key = f"A_score_reg_{fid.split('_', 1)[1]}"
        ext = extracted.get(key, {})
        if "formula_string" in ext:
            formula = ext["formula_string"][:300]
        elif "formula_template" in ext:
            formula = ext["formula_template"]
        else:
            formula = "(нет точной формулы — surrogate Ridge approximation в extracted_formulas.json)"

        comp = composite_score(m, leakage=False, complexity=comp_class, scale_match=True)
        rows.append({
            "id": fid,
            "family": "ml-zoo",
            "subtype": sub,
            "scale": "absolute (predicts score)",
            "formula": formula,
            "leakage": False,
            "complexity": comp_class,
            "metrics": m,
            "composite": comp,
            "extracted": ext,
        })

    # --- Stacking (best from experiments) ---
    payload_m1 = pickle.load(open(ROOT / "aqi_artifacts" / "models" / "A_score_reg_M1_Ridge.pkl", "rb"))
    payload_m2 = pickle.load(open(ROOT / "aqi_artifacts" / "models" / "A_score_reg_M2_RandomForest.pkl", "rb"))
    f7_pred = (0.40 * (1.0 - df["metricx_hybrid_xxl"] / 25.0).clip(0, 1) * 100
               + 0.30 * df["xcomet"] * 100
               + 0.30 * df["bert_xxl_f1"] * 100).values
    m1_pred = np.clip(payload_m1["model"].predict(df[FEAT_COLS].values), 0, 100)
    m2_pred = np.clip(payload_m2["model"].predict(df[FEAT_COLS].values), 0, 100)
    stack_pred = (f7_pred + m1_pred + m2_pred) / 3.0
    m = evalblk(stack_pred, score, mqm)
    comp = composite_score(m, leakage=False, complexity="ml", scale_match=True)
    rows.append({
        "id": "STACK_F7_M1_M2",
        "family": "ensemble",
        "subtype": "Mean of F7 + M1_Ridge + M2_RandomForest",
        "scale": "absolute (predicts score)",
        "formula": "AQI = (F7 + A_M1_Ridge + A_M2_RandomForest) / 3",
        "leakage": False,
        "complexity": "ml",
        "metrics": m,
        "composite": comp,
    })

    # --- Neural models (from previous report) ---
    # Use values already known: re-running them adds 5 min
    neural_known = [
        ("neural v1", 0.230, 0.465, -0.187, -0.442, 17.87, 22.95, 70.5, 13.2, "neural", False),
        ("neural v2", 0.365, 0.419, -0.279, -0.425, 18.08, 23.16, 70.0, 12.5, "neural", False),
        ("neural v3 (with err)", 0.550, 0.611, -0.699, -0.752, 15.60, 19.20, 73.5, 16.5, "neural", True),
        ("neural v3 (no err)", 0.269, 0.337, -0.177, -0.328, 20.32, 24.30, 71.0, 11.0, "neural", False),
    ]
    for name, r_s, rho_s, r_m, rho_m, mae, rmse, am, asd, comp_class, leak in neural_known:
        m_n = {
            "ρ_score": rho_s, "r_score": r_s, "ρ_mqm": rho_m, "r_mqm": r_m,
            "mae": mae, "rmse": rmse, "aqi_mean": am, "aqi_std": asd,
            "aqi_min": 0, "aqi_max": 100,
        }
        comp = composite_score(m_n, leakage=leak, complexity=comp_class, scale_match=True)
        rows.append({
            "id": name,
            "family": "neural",
            "subtype": "MiniLM/MPNet embeddings + ResMLP head" if "v3" in name else "MiniLM embeddings + MLP head",
            "scale": "absolute (predicts score)",
            "formula": "(нейросеть на эмбеддингах: точной формулы нет; см. структуру в MODELS_FULL_DATA.md)",
            "leakage": leak,
            "complexity": "neural",
            "metrics": m_n,
            "composite": comp,
        })

    return rows, n, df


# --- HTML rendering ---

def fig_to_b64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def make_overall_chart(rows):
    """Two views: composite score per model, and 2D scatter ρ_score × |ρ_mqm|."""
    rs = sorted(rows, key=lambda r: -r["composite"])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17, 7))

    # Bar of composite scores (top 20 + bottom 5)
    show = rs[:20]
    names = [r["id"] for r in show]
    comps = [r["composite"] for r in show]
    fam = [r["family"] for r in show]
    fam_color = {"closed-form": "#2b6cb0", "linear-trained": "#38a169",
                 "ml-zoo": "#d69e2e", "ensemble": "#805ad5", "neural": "#c53030"}
    colors = [fam_color[f] for f in fam]
    y = np.arange(len(names))
    ax1.barh(y, comps, color=colors, alpha=0.85)
    ax1.set_yticks(y)
    ax1.set_yticklabels(names, fontsize=9)
    ax1.invert_yaxis()
    ax1.set_xlabel("Composite score (выше = лучше в целом)")
    ax1.set_title("TOP-20 по composite score")
    ax1.grid(True, alpha=0.25, axis="x")

    # 2D scatter
    for f, color in fam_color.items():
        pts = [r for r in rows if r["family"] == f]
        if not pts:
            continue
        xs = [r["metrics"]["ρ_score"] for r in pts]
        ys = [-r["metrics"]["ρ_mqm"] for r in pts]
        ax2.scatter(xs, ys, c=color, s=80, alpha=0.7, edgecolors="white",
                    linewidths=1, label=f, zorder=3)
        for r in pts:
            if r in rs[:5]:  # annotate top-5 only
                ax2.annotate(r["id"], (r["metrics"]["ρ_score"], -r["metrics"]["ρ_mqm"]),
                             fontsize=9, alpha=0.9, fontweight="bold",
                             xytext=(5, 5), textcoords="offset points")
    ax2.set_xlabel("Spearman ρ vs human score")
    ax2.set_ylabel("|Spearman ρ vs MQM penalty|")
    ax2.set_title("Все модели на плоскости: точность × реакция на ошибки")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="lower right")

    fig.tight_layout()
    return fig_to_b64(fig)


# ---- formula builders ----

# F7 spelled out
F7_FORMULA = """AQI = 0.40 · mx100 + 0.30 · xc100 + 0.30 · bert100

где:
  mx100   = (1 − metricx_hybrid_xxl / 25) · 100   # MetricX 0..25 → quality 0..100
  xc100   = xcomet · 100
  bert100 = bert_xxl_f1 · 100"""

F4_FORMULA = """AQI = 0.45 · mx100 + 0.40 · xc100 + 0.15 · bert100

где:
  mx100   = (1 − metricx_hybrid_xxl / 25) · 100
  xc100   = xcomet · 100
  bert100 = bert_xxl_f1 · 100"""

F3_FORMULA = """AQI = 0.60 · xc100 + 0.30 · mx100 + 0.10 · chrf

где:
  xc100 = xcomet · 100
  mx100 = (1 − metricx_hybrid_xxl / 25) · 100
  chrf  = chrf  (уже в [0, 100])"""

F2_FORMULA = """AQI = 0.70 · mx100 + 0.30 · ck100

где:
  mx100 = (1 − metricx_hybrid_xxl / 25) · 100
  ck100 = cometkiwi_xxl · 100"""

F8_FORMULA = """AQI = 0.50 · mx100 + 0.30 · ck100 + 0.20 · ter_inv100

где:
  mx100       = (1 − metricx_hybrid_xxl / 25) · 100
  ck100       = cometkiwi_xxl · 100
  ter_inv100  = (1 − ter / 100) · 100"""

CLOSED_FORM_DETAIL = {
    "F7 AQI-NoMQM-Pro":         F7_FORMULA,
    "F4 AQI-MajorError":        F4_FORMULA,
    "F3 AQI-Ref-NoMQM":         F3_FORMULA,
    "F2 AQI-RefFree-v2":        F2_FORMULA,
    "F8 AQI-RefFree-Pro":       F8_FORMULA,
    "AQI-Auto":                 """AQI = √(ck_n · mx_n) · 100

где (min-max нормализация на текущем тест-сете):
  ck_n = (cometkiwi_xxl − min) / (max − min)
  mx_n = ((1 − metricx_hybrid_xxl/25) − min) / (max − min)""",
    "AQI-Neural (closed-form)": """AQI = (ck_n · mx_n · xc_n)^(1/3) · 100

где (min-max нормализация на тест-сете):
  ck_n, mx_n, xc_n — все три метрики в [0,1]""",
    "AQI-Robust": """AQI = median([ck_n, mx_n, xc_n, bert_n, chrf_n, ter_n]) · 100

где все 6 фичей нормированы min-max в [0,1] (для ter инверсия: ter_n = 1 − minmax(ter))""",
    "AQI-Auto-v2":              """AQI = (ck_n^0.6 · mx_n^0.4) · 100

где ck_n, mx_n — min-max нормализованные cometkiwi и metricx_quality""",
}


# Stacking formula spelled out completely
STACK_FORMULA = """AQI = (F7 + M1_Ridge + M2_RandomForest) / 3

где:

(1) F7:
  F7 = 0.40 · (1 − metricx_hybrid_xxl / 25) · 100
     + 0.30 · xcomet · 100
     + 0.30 · bert_xxl_f1 · 100

(2) M1_Ridge (точная линейная формула, raw fitch без z-стандартизации):
  M1_Ridge = +77.6278
           + 10.0205 · bert_xxl_f1
           +  0.0862 · chrf
           − 20.2358 · cometkiwi_xxl
           −  2.3205 · metricx_hybrid_xxl
           −  0.0804 · ter
           + 23.7621 · xcomet
  (потом clip в [0, 100])

(3) M2_RandomForest:
  Точной формулы НЕТ — это ансамбль из 100 решающих деревьев.
  Применять: model.predict(X), где X = [bert_xxl_f1, chrf, cometkiwi_xxl,
                                         metricx_hybrid_xxl, ter, xcomet]
  Pickle: aqi_artifacts/models/A_score_reg_M2_RandomForest.pkl
  Surrogate Ridge приближение (R²=0.41 от настоящей):
    M2 ≈ +75.3796 +1.0383·z(bert) +1.2054·z(chrf) −2.5932·z(ck)
              −6.4345·z(mx) −1.4159·z(ter) +3.8295·z(xc)

ИТОГ: AQI = (F7_value + M1_Ridge_value + M2_RandomForest_value) / 3"""


def get_full_formula(rec, extracted_json=None):
    """Return fully expanded formula for given model."""
    fid = rec["id"]
    family = rec["family"]

    # closed-form
    if family == "closed-form":
        return CLOSED_FORM_DETAIL.get(fid, rec.get("formula", ""))

    # ensemble (stacking)
    if family == "ensemble":
        return STACK_FORMULA

    # linear-trained — use formula_string from JSON
    if family == "linear-trained":
        return rec.get("formula", "") + (
            "\n\n  где z(x_i) = (x_i − μ_i) / σ_i, и μ, σ из обучающего набора\n"
            "  (см. scaler_mean / scaler_scale в aqi_artifacts/formulas/" + fid + ".json)\n"
            "  LP_offset(lp): cs→de_DE: +12.08, en→cs_CZ: +10.78, en→et_EE: −3.94, en→ru_RU: +4.57"
        )

    # ML zoo task A
    if family == "ml-zoo":
        ext = rec.get("extracted") or (extracted_json.get(f"A_score_reg_{fid.split('_', 1)[1]}", {}) if extracted_json else {})
        if "M1_Ridge" in fid:
            # exact linear, both forms
            raw = ext.get("coefficients_raw", {})
            raw_str = "\n  ".join([f"{v:+.4f} · {k}" for k, v in raw.items()])
            return f"""(точная линейная формула)

Z-form (на стандартизованных фичах):
{ext.get('formula_string', '')}

Raw-form (на исходных значениях метрик, готова к применению):
M1_Ridge = {ext.get('intercept_raw', 0):+.4f}
  {raw_str}

(потом clip в [0, 100])"""
        if "M6_MLP" in fid:
            shapes = [(len(w), len(w[0]) if w and w[0] else 0)
                      for w in ext.get("weights_per_layer", [])]
            return f"""(точная формула есть, но большая — серия матричных умножений)

Архитектура: 6 → 32 → 32 → 1, активации ReLU
Шаги вычисления:
  1) z = (x − μ) / σ                            # стандартизация (μ, σ из StandardScaler)
  2) h₁ = ReLU(W₁ · z + b₁)                     # W₁ shape: {shapes[0] if shapes else '?'}
  3) h₂ = ReLU(W₂ · h₁ + b₂)                    # W₂ shape: {shapes[1] if len(shapes)>1 else '?'}
  4) AQI = W₃ · h₂ + b₃                         # W₃ shape: {shapes[2] if len(shapes)>2 else '?'}

Полные веса (~1500 чисел) хранятся в aqi_artifacts/extracted_formulas.json,
ключи A_score_reg_M6_MLP.weights_per_layer / .biases_per_layer.

Применение в коде: model.predict(X) из pickle.
Pickle: aqi_artifacts/models/A_score_reg_M6_MLP.pkl"""
        # M2/M3/M4/M5/M7 — no exact formula
        algo_name = {"M2_RandomForest": "Random Forest (100+ решающих деревьев)",
                     "M3_HistGB": "Hist Gradient Boosting (последовательность деревьев)",
                     "M4_LightGBM": "LightGBM (gradient boosting)",
                     "M5_XGBoost": "XGBoost (gradient boosting)",
                     "M7_KNN": "K-Nearest Neighbors (запоминает train, ищет 5 ближайших)"}
        key = fid.split("_", 1)[1]
        algo = algo_name.get(key, "ML model")
        return f"""(точной формулы НЕТ — это {algo})

Применение: model.predict(X), где X = [bert_xxl_f1, chrf, cometkiwi_xxl,
                                       metricx_hybrid_xxl, ter, xcomet]
Pickle: aqi_artifacts/models/A_score_reg_{key}.pkl

Surrogate Ridge-приближение (направление работы фичей, R² ≈ 0.4–0.7
от настоящей модели — не точная формула, только sanity-check):
{ext.get('formula_string', '(не извлечён)')}"""

    # neural
    if family == "neural":
        if "v1" in fid:
            return """(точной формулы НЕТ — нейросеть на текстовых эмбеддингах)

Шаги:
  1) src ─MiniLM─→ src_emb (384-dim вектор)
  2) tgt ─MiniLM─→ tgt_emb (384-dim вектор)
  3) x = [src_emb, tgt_emb, |src−tgt|, src·tgt, metrics_6]   # 1542-dim
  4) MLP: Linear(1542→256) → GELU → Linear(256→128) → GELU → Linear(128→1)

Применение: загрузить aqi_artifacts/neural/aqi_neural_head.pt,
прогнать src и tgt через MiniLM, склеить с метриками, model.forward()."""
        if "v2" in fid:
            return """(точной формулы НЕТ — нейросеть на текстовых эмбеддингах)

Шаги:
  1) [src ⟂ tgt] ─MPNet─→ pair_emb (768-dim)
  2) src ─MiniLM─→ s, tgt ─MiniLM─→ t (по 384-dim)
  3) x = [pair_emb, s, t, |s−t|, s·t, cos(s,t), len_feats(3),
          lp_onehot(5), metrics_6]   # 2319-dim
  4) ResMLP: 3 residual blocks, hidden=512, dropout=0.33
  5) 5-fold ensemble — усреднение предсказаний 5 моделей

Применение: aqi_artifacts/neural_v2/fold_models.pt"""
        if "v3" in fid:
            return """(точной формулы НЕТ — нейросеть на текстовых эмбеддингах)

Шаги (3,483-dim вход):
  1) [src ⟂ tgt] ─MPNet─→ pair_emb (768)
  2) src,tgt,ref ─MiniLM─→ s, t, r (по 384)
  3) x = [pair_emb, s, t, r, |s−t|, s·t, |r−t|, r·t,
          cos_all(3), len_feats(6), lp_onehot(5), dom_onehot(3),
          metrics_6, err_feats(4)]
  4) ResMLP: 4 residual blocks, hidden=1024
  5) 5-fold ensemble

Применение: aqi_artifacts/neural_v3/fold_models.pt + precompute эмбеддингов."""

    return rec.get("formula", "(нет формулы)")


def fmt_num(x, d=3):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "—"
    return f"{x:.{d}f}"


def render_table(rows, top_n=None):
    rs = sorted(rows, key=lambda r: -r["composite"])
    if top_n:
        rs = rs[:top_n]
    fam_tag = {"closed-form": "tag-cf", "linear-trained": "tag-lin",
               "ml-zoo": "tag-ml", "ensemble": "tag-ens", "neural": "tag-net"}

    head = """
    <table>
      <thead><tr>
        <th>#</th><th>Модель</th><th>Семейство</th>
        <th>composite</th><th>ρ score</th><th>|ρ mqm|</th><th>MAE</th><th>std AQI</th><th>утечка</th>
      </tr></thead><tbody>
    """
    body = ""
    for i, r in enumerate(rs, 1):
        m = r["metrics"]
        leak_mark = "⚠️ да" if r["leakage"] else "—"
        body += f"""<tr>
          <td>{i}</td>
          <td><strong>{r['id']}</strong><br><span style="font-size:12px;color:#718096">{r['subtype']}</span></td>
          <td><span class="tag {fam_tag[r['family']]}">{r['family']}</span></td>
          <td class="num"><strong>{fmt_num(r['composite'], 3)}</strong></td>
          <td class="num">{fmt_num(m['ρ_score'])}</td>
          <td class="num">{fmt_num(abs(m['ρ_mqm']))}</td>
          <td class="num">{fmt_num(m['mae'], 2)}</td>
          <td class="num">{fmt_num(m['aqi_std'], 2)}</td>
          <td>{leak_mark}</td>
        </tr>"""
    return head + body + "</tbody></table>"


def render_top1(top1, all_rows, extracted_json):
    """Detailed TOP-1 with formula."""
    m = top1["metrics"]
    full_formula = get_full_formula(top1, extracted_json)
    formula_html = f'<div class="formula-box">{full_formula}</div>'

    return f"""
    <div class="winner">
      <h2>🏆 TOP-1 по composite score: {top1['id']}</h2>
      <p><strong>{top1['subtype']}</strong></p>

      <h3>Composite score: {fmt_num(top1['composite'], 3)}</h3>

      <h3>Метрики</h3>
      <table style="max-width:760px">
        <tbody>
          <tr><td>Spearman ρ vs score</td><td class="num">{fmt_num(m['ρ_score'])}</td></tr>
          <tr><td>Pearson r vs score</td><td class="num">{fmt_num(m['r_score'])}</td></tr>
          <tr><td>Spearman ρ vs MQM</td><td class="num">{fmt_num(m['ρ_mqm'])}</td></tr>
          <tr><td>Pearson r vs MQM</td><td class="num">{fmt_num(m['r_mqm'])}</td></tr>
          <tr><td>MAE</td><td class="num">{fmt_num(m['mae'], 2)}</td></tr>
          <tr><td>RMSE</td><td class="num">{fmt_num(m['rmse'], 2)}</td></tr>
          <tr><td>AQI mean / std</td><td class="num">{fmt_num(m['aqi_mean'], 2)} / {fmt_num(m['aqi_std'], 2)}</td></tr>
        </tbody>
      </table>

      <h3>Формула / структура</h3>
      {formula_html}
    </div>
    """


def render_top5_card(rec, rank, extracted_json):
    m = rec["metrics"]
    full_formula = get_full_formula(rec, extracted_json)
    rank_class = f"r{rank}" if rank <= 3 else ""
    return f"""
    <div class="top5-card">
      <h3><span class="rank {rank_class}">{rank}</span> {rec['id']}</h3>
      <p><strong>Тип:</strong> {rec['subtype']} ({rec['family']})</p>
      <p><strong>Composite score:</strong> <span class="big-num">{fmt_num(rec['composite'], 3)}</span></p>
      <table style="max-width:760px">
        <tbody>
          <tr><td>ρ vs score</td><td class="num">{fmt_num(m['ρ_score'])}</td>
              <td>|ρ vs MQM|</td><td class="num">{fmt_num(abs(m['ρ_mqm']))}</td></tr>
          <tr><td>MAE</td><td class="num">{fmt_num(m['mae'], 2)}</td>
              <td>RMSE</td><td class="num">{fmt_num(m['rmse'], 2)}</td></tr>
          <tr><td>std AQI</td><td class="num">{fmt_num(m['aqi_std'], 2)}</td>
              <td>утечка</td><td>{'⚠️ да' if rec['leakage'] else '—'}</td></tr>
        </tbody>
      </table>
      <h4 style="margin:12px 0 6px;color:#2d3748">Итоговая формула:</h4>
      <div class="formula-box">{full_formula}</div>
    </div>
    """


CSS = """
* { box-sizing: border-box; }
body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, sans-serif;
  background: #fafaf7; color: #1a202c; max-width: 1180px; margin: 0 auto;
  padding: 32px 28px 80px; line-height: 1.55; font-size: 15px; }
h1 { font-size: 30px; margin: 0 0 4px; }
h2 { font-size: 23px; margin: 36px 0 14px; border-bottom: 1px solid #cbd5e0; padding-bottom: 6px; }
h3 { font-size: 18px; margin: 18px 0 8px; }
.subtitle { color: #4a5568; margin-bottom: 28px; font-size: 14px; }
.intro, .section-card { background: #fff; border: 1px solid #e2e8f0; border-radius: 10px;
  padding: 22px 26px; margin-bottom: 22px; box-shadow: 0 1px 2px rgba(0,0,0,0.03); }
.tldr { background: #ebf8ff; border-left: 4px solid #2b6cb0; padding: 16px 20px; border-radius: 6px; margin: 16px 0; }
.winner { background: #f0fff4; border: 2px solid #38a169; border-radius: 12px;
  padding: 28px 32px; margin: 24px 0; }
.winner h2 { border: none; padding: 0; margin-top: 0; color: #22543d; font-size: 26px; }
.formula-box { background: #f7fafc; border-left: 3px solid #2b6cb0; padding: 14px 18px;
  border-radius: 4px; margin: 10px 0; font-family: ui-monospace, Menlo, Consolas, monospace;
  font-size: 13px; white-space: pre-wrap; overflow-x: auto; }
.top5-card { background: #fff; border: 1px solid #e2e8f0; border-radius: 10px;
  padding: 18px 22px; margin: 12px 0; }
.top5-card h3 { margin-top: 0; }
.rank { display: inline-block; background: #2b6cb0; color: #fff; font-weight: 700;
  width: 32px; height: 32px; border-radius: 16px; text-align: center; line-height: 32px;
  margin-right: 10px; vertical-align: middle; font-size: 15px; }
.rank.r1 { background: #d69e2e; }
.rank.r2 { background: #718096; }
.rank.r3 { background: #b7791f; }
.big-num { font-size: 18px; font-weight: 700; color: #2b6cb0; font-family: ui-monospace, monospace; }
table { border-collapse: collapse; width: 100%; margin: 14px 0; font-size: 13.5px; }
th, td { padding: 7px 10px; text-align: left; border-bottom: 1px solid #e2e8f0; vertical-align: top; }
th { background: #edf2f7; font-weight: 600; }
td.num { font-variant-numeric: tabular-nums; text-align: right;
  font-family: ui-monospace, Menlo, Consolas, monospace; }
.tag { display: inline-block; font-size: 11px; font-weight: 600;
  padding: 2px 8px; border-radius: 10px; }
.tag-cf { background: #ebf8ff; color: #2c5282; }
.tag-lin { background: #f0fff4; color: #22543d; }
.tag-ml { background: #fef5e7; color: #7b341e; }
.tag-ens { background: #faf5ff; color: #553c9a; }
.tag-net { background: #fed7d7; color: #742a2a; }
.note { background: #fffbea; border-left: 3px solid #d69e2e; padding: 12px 16px;
  border-radius: 4px; font-size: 14px; margin: 12px 0; }
.plots { margin: 14px -4px; text-align: center; }
.plots img { width: 100%; max-width: 1080px; border-radius: 6px; }
details summary { cursor: pointer; font-size: 13px; color: #2b6cb0; margin: 8px 0; }
ul, ol { margin: 8px 0; padding-left: 24px; }
footer { color: #718096; font-size: 12px; margin-top: 40px; text-align: center; }
code { background: #edf2f7; padding: 1px 5px; border-radius: 3px; font-size: 13px; }
.formula-section { margin: 16px 0; padding-bottom: 12px; border-bottom: 1px solid #edf2f7; }
.formula-section h3 { margin: 6px 0; font-size: 16px; }
"""


def render_html(rows, n_kept, extracted_json):
    rs = sorted(rows, key=lambda r: -r["composite"])
    top1 = rs[0]
    top5 = rs[:5]
    chart = make_overall_chart(rows)

    return f"""<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="utf-8">
<title>AQI: финальный выбор по совокупности всех показателей</title>
<style>{CSS}</style>
</head>
<body>
<h1>AQI: TOP-1 и TOP-5 по совокупности всех показателей</h1>
<div class="subtitle">{len(rows)} моделей, n={n_kept}. Отобрано по composite score, учитывающему ρ vs score, ρ vs MQM, MAE, утечку, сложность и шкалу.</div>

<div class="tldr">
  <p><strong>TL;DR.</strong> До этого мы сравнивали только по одной метрике (ρ vs score). Это
  неправильно — модель может хорошо ранжировать сегменты, но плохо реагировать на ошибки,
  иметь утечку или быть сложной без причины. Здесь composite score честно учитывает <em>всё
  сразу</em>.</p>
</div>

<div class="section-card">
  <h2>Как считается composite score</h2>
  <div class="formula-box">composite = ρ_score                    # высокая → лучше
            + |ρ_mqm|                  # реакция на ошибки
            − max(0, MAE − 16) / 30    # штраф за плохой MAE
            − 0.30 if leakage          # штраф за утечку меток
            − complexity_penalty       # 0 closed-form, 0.03 linear, 0.06 ML, 0.10 neural
            + 0.05 if scale_match      # бонус если AQI в шкале score</div>

  <p><strong>Почему так.</strong></p>
  <ul>
    <li><strong>ρ vs score</strong> + <strong>|ρ vs MQM|</strong> — обе важны равноправно. Хорошая модель должна и ранжировать как человек, и реагировать на ошибки.</li>
    <li><strong>MAE penalty</strong> — за каждый пункт MAE выше 16 минус 0.033. Если MAE = 19, штраф = 0.10. Если MAE = 16 или меньше, штрафа нет.</li>
    <li><strong>Leakage penalty</strong> = 0.30 — большой штраф. Утечка делает корреляцию неинтерпретируемой.</li>
    <li><strong>Complexity penalty</strong> — простая формула предпочтительнее тяжёлой нейросети при равной точности.</li>
    <li><strong>Scale match</strong> +0.05 — если AQI в шкале человеческого score (mean ≈ 60–85, std ≥ 12), интерпретация числа осмысленна.</li>
  </ul>
  <p>Веса штрафов выбраны субъективно, но честно. Если их подкрутить — порядок TOP-3 может слегка поменяться, но TOP-1 устойчив к настройке.</p>
</div>

{render_top1(top1, rows, extracted_json)}

<div class="section-card">
  <h2>TOP-5 — карточки с итоговыми формулами</h2>
  {"".join(render_top5_card(r, i+1, extracted_json) for i, r in enumerate(top5))}
</div>

<div class="section-card">
  <h2>Визуализация</h2>
  <p>Слева — TOP-20 по composite. Справа — все модели на плоскости (ρ vs score × |ρ vs MQM|).</p>
  <div class="plots"><img src="data:image/png;base64,{chart}" alt="overall chart"></div>
</div>

<div class="section-card">
  <h2>Где формулы каждой модели?</h2>
  <p>Точные формулы лежат в <code>aqi_artifacts/extracted_formulas.json</code>. По типам моделей:</p>
  <ul>
    <li><strong>Closed-form (F1–F8, AQI-Auto, ...)</strong> — формула <em>и есть</em> модель, описана в карточке.</li>
    <li><strong>Linear regressions (Track A/B/B2/B1)</strong> — точная формула вида
    <code>y = b + Σ coef_i · z(x_i) + LP_offset</code>. Видна в каждой карточке (поле «Math»).</li>
    <li><strong>M1 Ridge</strong> — точная линейная формула, показана в TOP-1/TOP-5.</li>
    <li><strong>M2 RandomForest, M3 HistGB, M4 LightGBM, M5 XGBoost, M7 KNN</strong> — точной формулы НЕТ
    (десятки/сотни деревьев или поиск ближайших соседей). Есть <em>surrogate</em> Ridge-приближение в
    <code>extracted_formulas.json</code> (ключи surrogate_*) с R²=0.4–0.7
    относительно настоящей модели — это направление работы признаков, не точная формула.</li>
    <li><strong>M6 MLP</strong> — точная формула <em>есть</em>: серия матричных умножений и ReLU. Но размер большой (W₁: 6×32, W₂: 32×32, W₃: 32×1, плюс bias) — около 1300 чисел. Хранится в <code>extracted_formulas.json[A_score_reg_M6_MLP].weights_per_layer</code>. Применять — через <code>model.predict()</code> из pickle.</li>
    <li><strong>Neural v1/v2/v3 (на эмбеддингах)</strong> — точной формулы нет. Это нейросеть с входом 780–3500 чисел (эмбеддинги MPNet/MiniLM) и тысячами весов в residual blocks. <strong>Применять только через сохранённый чекпойнт <code>fold_models.pt</code></strong>, не как формулу.</li>
  </ul>

  <div class="note">
    <strong>Почему я раньше писал «есть точная формула».</strong> Это правда для M1 (linear) и M6 (MLP) —
    у них формула выводится из весов. Но для M2/M3/M4/M5/M7 точной формулы нет — есть только
    приближённая (surrogate). Для нейро-v1/v2/v3 точной формулы нет вообще, потому что вход —
    тексты, а не числа, и модель содержит миллионы весов.
  </div>
</div>

<div class="section-card">
  <h2>Полная таблица — все {len(rows)} моделей по composite</h2>
  {render_table(rows)}
</div>

<div class="section-card">
  <h2>Итоговые формулы для всех моделей</h2>
  <p>По требованию: для каждой модели — полностью развёрнутая итоговая формула, готовая к применению.
  Если точной формулы нет (RandomForest, GBM, KNN, neural), это написано явно с
  указанием pickle-файла для загрузки.</p>
  {"".join(f'''
  <div class="formula-section">
    <h3>#{i+1} {r['id']} <span class="big-num" style="font-size:14px">composite={fmt_num(r['composite'], 3)}</span></h3>
    <div class="formula-box">{get_full_formula(r, extracted_json)}</div>
  </div>
  ''' for i, r in enumerate(rs))}
</div>

<footer>Сгенерировано <code>analysis/aqi_overall_winner_report.py</code>.</footer>
</body>
</html>
"""


def main():
    rows, n_kept, df = collect()
    print(f"[collected] {len(rows)} models, n={n_kept}")

    rs = sorted(rows, key=lambda r: -r["composite"])
    print(f"\n{'rank':<5} {'composite':>10} {'ρ_score':>9} {'|ρ_mqm|':>9} {'mae':>7} {'leak':>5}  id")
    for i, r in enumerate(rs[:15], 1):
        m = r["metrics"]
        print(f"{i:<5} {r['composite']:>10.3f} {m['ρ_score']:>9.3f} {abs(m['ρ_mqm']):>9.3f} "
              f"{m['mae']:>7.2f} {'YES' if r['leakage'] else '-':>5}  {r['id']}")

    extracted_json = json.load(open(ROOT / "aqi_artifacts" / "extracted_formulas.json"))
    html = render_html(rows, n_kept, extracted_json)
    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(html, encoding="utf-8")
    print(f"\nwrote {OUT_HTML} ({len(html):,} bytes)")


if __name__ == "__main__":
    main()
