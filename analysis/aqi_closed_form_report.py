"""
HTML report: closed-form AQI formulas (no MQM, no human-score dependency)
evaluated on 600_merged_test.csv.

Formulas come from formulas_comp/AQI_FORMULAS_EXTRACTED.md §1.1–1.2,
filtered to those that do NOT depend on MQM or human score.
"""

from __future__ import annotations

import base64
import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
TEST_CSV = ROOT / "data" / "600_merged_test.csv"
OUT_HTML = ROOT / "final_reports" / "aqi_closed_form_no_mqm.html"

FEAT_COLS = [
    "bert_xxl_f1",
    "chrf",
    "cometkiwi_xxl",
    "metricx_hybrid_xxl",
    "ter",
    "xcomet",
]


# ----- normalisation -----

def minmax(s: pd.Series) -> pd.Series:
    lo, hi = s.min(), s.max()
    if hi - lo < 1e-12:
        return pd.Series(np.zeros(len(s)), index=s.index)
    return (s - lo) / (hi - lo)


def prep_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build all derived features used by the 9 formulas."""
    out = pd.DataFrame(index=df.index)

    # quality-direction transforms
    mx_quality = (1.0 - df["metricx_hybrid_xxl"] / 25.0).clip(0.0, 1.0)
    ter_inv = (1.0 - df["ter"] / 100.0).clip(0.0, 1.0)

    # min-max [0,1] (legacy *_n)
    out["ck_n"] = minmax(df["cometkiwi_xxl"])
    out["mx_n"] = minmax(mx_quality)
    out["xc_n"] = minmax(df["xcomet"])
    out["bert_n"] = minmax(df["bert_xxl_f1"])
    out["chrf_n"] = minmax(df["chrf"])
    out["ter_n"] = minmax(ter_inv)  # already inverted, then min-max

    # *100 forms (F-formulas)
    out["mx100"] = mx_quality * 100.0
    out["xc100"] = df["xcomet"] * 100.0
    out["ck100"] = df["cometkiwi_xxl"] * 100.0
    out["bert100"] = df["bert_xxl_f1"] * 100.0
    out["chrf100"] = df["chrf"]  # already [0,100]
    out["ter_inv100"] = ter_inv * 100.0

    return out


# ----- formulas -----

def aqi_auto(f):       return np.sqrt(f["ck_n"] * f["mx_n"]) * 100.0
def aqi_neural(f):     return (f["ck_n"] * f["mx_n"] * f["xc_n"]) ** (1.0 / 3.0) * 100.0
def aqi_robust(f):
    cols = ["ck_n", "mx_n", "xc_n", "bert_n", "chrf_n", "ter_n"]
    return f[cols].median(axis=1) * 100.0
def aqi_auto_v2(f):    return (f["ck_n"] ** 0.6) * (f["mx_n"] ** 0.4) * 100.0
def f2_reffree(f):     return f["mx100"] * 0.70 + f["ck100"] * 0.30
def f3_ref_nomqm(f):   return f["xc100"] * 0.60 + f["mx100"] * 0.30 + f["chrf100"] * 0.10
def f4_majorerror(f):  return f["mx100"] * 0.45 + f["xc100"] * 0.40 + f["bert100"] * 0.15
def f7_nomqm_pro(f):   return f["mx100"] * 0.40 + f["xc100"] * 0.30 + f["bert100"] * 0.30
def f8_reffree_pro(f): return f["mx100"] * 0.50 + f["ck100"] * 0.30 + f["ter_inv100"] * 0.20


FORMULAS = [
    {
        "id": "AQI-Auto",
        "fn": aqi_auto,
        "latex": r"\mathrm{AQI} \;=\; \sqrt{ck_n \cdot mx_n}\,\cdot 100",
        "uses": ["cometkiwi_xxl", "metricx_hybrid_xxl"],
        "intuition": (
            "Геометрическое среднее двух QE-метрик. Штрафует асимметрию: "
            "если одна из метрик низкая, итог тянется к ней (свойство "
            "geometric mean). Не использует ссылочный перевод. Min-max "
            "нормализация делает скор зависимым от состава теста."
        ),
        "scale": "minmax",
    },
    {
        "id": "AQI-Neural (closed-form)",
        "fn": aqi_neural,
        "latex": r"\mathrm{AQI} \;=\; (ck_n \cdot mx_n \cdot xc_n)^{1/3}\,\cdot 100",
        "uses": ["cometkiwi_xxl", "metricx_hybrid_xxl", "xcomet"],
        "intuition": (
            "Кубическое геометрическое среднее трёх QE/нейро-метрик. "
            "Добавляет XCOMET к Auto для устойчивости — три независимых "
            "сигнала качества дают меньше ложных пиков. Так же штрафует "
            "асимметрию."
        ),
        "scale": "minmax",
    },
    {
        "id": "AQI-Robust",
        "fn": aqi_robust,
        "latex": r"\mathrm{AQI} \;=\; \mathrm{median}\!\bigl([ck_n, mx_n, xc_n, bert_n, chrf_n, ter_n]\bigr)\,\cdot 100",
        "uses": ["cometkiwi_xxl", "metricx_hybrid_xxl", "xcomet", "bert_xxl_f1", "chrf", "ter"],
        "intuition": (
            "Медиана по всем 6 нормализованным метрикам. Робастна к "
            "выбросам отдельной метрики (одна метрика-аутлайер не "
            "сдвинет результат). Цена робастности — низкая чувствительность "
            "к экстремумам."
        ),
        "scale": "minmax",
    },
    {
        "id": "AQI-Auto-v2",
        "fn": aqi_auto_v2,
        "latex": r"\mathrm{AQI} \;=\; (ck_n^{0.6} \cdot mx_n^{0.4})\,\cdot 100",
        "uses": ["cometkiwi_xxl", "metricx_hybrid_xxl"],
        "intuition": (
            "Взвешенное геометрическое среднее: больший вес у CometKiwi "
            "(0.6) против MetricX (0.4). Та же геометрическая природа "
            "что у Auto, но с приоритетом одной метрики."
        ),
        "scale": "minmax",
    },
    {
        "id": "F2 AQI-RefFree-v2",
        "fn": f2_reffree,
        "latex": r"\mathrm{AQI} \;=\; 0.70 \cdot mx_{100} \;+\; 0.30 \cdot ck_{100}",
        "uses": ["metricx_hybrid_xxl", "cometkiwi_xxl"],
        "intuition": (
            "Линейная комбинация двух reference-free метрик. MetricX "
            "доминирует (0.7). Без min-max — шкала абсолютная, сопоставима "
            "между разными тест-сетами."
        ),
        "scale": "absolute",
    },
    {
        "id": "F3 AQI-Ref-NoMQM",
        "fn": f3_ref_nomqm,
        "latex": r"\mathrm{AQI} \;=\; 0.60 \cdot xc_{100} \;+\; 0.30 \cdot mx_{100} \;+\; 0.10 \cdot chrf",
        "uses": ["xcomet", "metricx_hybrid_xxl", "chrf"],
        "intuition": (
            "XCOMET-центричная: нейро-метрика (0.6) + MetricX (0.3) + "
            "поверхностная chrF (0.1). Использует ссылочный перевод "
            "(XCOMET и chrF reference-based), но не MQM."
        ),
        "scale": "absolute",
    },
    {
        "id": "F4 AQI-MajorError",
        "fn": f4_majorerror,
        "latex": r"\mathrm{AQI} \;=\; 0.45 \cdot mx_{100} \;+\; 0.40 \cdot xc_{100} \;+\; 0.15 \cdot bert_{100}",
        "uses": ["metricx_hybrid_xxl", "xcomet", "bert_xxl_f1"],
        "intuition": (
            "Смещена в сторону детекции крупных ошибок: MetricX и XCOMET "
            "оба чувствительны к major-нарушениям смысла. BERTScore "
            "F1 (0.15) добавляет семантическую опору."
        ),
        "scale": "absolute",
    },
    {
        "id": "F7 AQI-NoMQM-Pro",
        "fn": f7_nomqm_pro,
        "latex": r"\mathrm{AQI} \;=\; 0.40 \cdot mx_{100} \;+\; 0.30 \cdot xc_{100} \;+\; 0.30 \cdot bert_{100}",
        "uses": ["metricx_hybrid_xxl", "xcomet", "bert_xxl_f1"],
        "intuition": (
            "Те же три метрики что и F4, но более равномерное распределение "
            "весов. Меньше акцент на ошибочных метриках, больше на "
            "семантическом BERT-сходстве."
        ),
        "scale": "absolute",
        "note": (
            "В <code>aqi_v2_calibration.json</code> заявлены веса "
            "<code>[0.35, 0.20, 0.45]</code>, но в коде "
            "<code>analysis/aqi_test_evaluation.py</code> используются "
            "<code>[0.4, 0.3, 0.3]</code>. Берём импл-версию."
        ),
    },
    {
        "id": "F8 AQI-RefFree-Pro",
        "fn": f8_reffree_pro,
        "latex": r"\mathrm{AQI} \;=\; 0.50 \cdot mx_{100} \;+\; 0.30 \cdot ck_{100} \;+\; 0.20 \cdot (1-\mathrm{ter}/100) \cdot 100",
        "uses": ["metricx_hybrid_xxl", "cometkiwi_xxl", "ter"],
        "intuition": (
            "Reference-free версия с TER-инверсией. MetricX (0.5) + "
            "CometKiwi (0.3) + edit-distance (0.2). Может работать без "
            "ссылочного перевода (TER может считаться против src или "
            "back-translation, в данных уже посчитан)."
        ),
        "scale": "absolute",
        "note": (
            "В калибровочном JSON заявлены <code>[0.5, 0.3, 0.2]</code>, "
            "в коде совпадает. Третий член зависит от TER, который сам "
            "по себе reference-based."
        ),
    },
]


# ----- evaluation -----

def safe_corr(x, y, kind):
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 3:
        return np.nan, np.nan
    if kind == "pearson":
        r, p = stats.pearsonr(x[mask], y[mask])
    else:
        r, p = stats.spearmanr(x[mask], y[mask])
    return r, p


def evaluate_one(aqi: pd.Series, score: pd.Series, mqm: pd.Series):
    aqi_v = aqi.values.astype(float)
    score_v = score.values.astype(float)
    mqm_v = mqm.values.astype(float)

    r_score_p, _ = safe_corr(aqi_v, score_v, "pearson")
    r_score_s, _ = safe_corr(aqi_v, score_v, "spearman")
    r_mqm_p, _ = safe_corr(aqi_v, mqm_v, "pearson")
    r_mqm_s, _ = safe_corr(aqi_v, mqm_v, "spearman")
    diff = aqi_v - score_v
    diff = diff[np.isfinite(diff)]
    mae = float(np.mean(np.abs(diff))) if diff.size else float("nan")
    rmse = float(np.sqrt(np.mean(diff ** 2))) if diff.size else float("nan")

    return {
        "pearson_score": r_score_p,
        "spearman_score": r_score_s,
        "pearson_mqm": r_mqm_p,
        "spearman_mqm": r_mqm_s,
        "mae_score": mae,
        "rmse_score": rmse,
        "aqi_mean": float(np.nanmean(aqi_v)),
        "aqi_std": float(np.nanstd(aqi_v)),
        "aqi_min": float(np.nanmin(aqi_v)),
        "aqi_max": float(np.nanmax(aqi_v)),
    }


# ----- plots -----

def fig_to_b64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def make_formula_plots(name, aqi, score, mqm):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    # scatter vs human
    ax = axes[0]
    ax.scatter(aqi, score, s=10, alpha=0.45, color="#2b6cb0", edgecolors="none")
    ax.set_xlabel("AQI")
    ax.set_ylabel("human score")
    ax.set_title(f"{name}  vs human score")
    ax.grid(True, alpha=0.25)

    # scatter vs mqm
    ax = axes[1]
    ax.scatter(aqi, mqm, s=10, alpha=0.45, color="#c53030", edgecolors="none")
    ax.set_xlabel("AQI")
    ax.set_ylabel("MQM penalty (5·major + 1·minor)")
    ax.set_title(f"{name}  vs MQM penalty")
    ax.grid(True, alpha=0.25)

    # histogram
    ax = axes[2]
    ax.hist(aqi.dropna(), bins=40, color="#4a5568", alpha=0.85)
    ax.set_xlabel("AQI")
    ax.set_ylabel("count")
    ax.set_title(f"{name}  distribution")
    ax.grid(True, alpha=0.25)

    fig.tight_layout()
    return fig_to_b64(fig)


def make_comparison_bar(rows):
    names = [r["id"] for r in rows]
    s_score = [r["metrics"]["spearman_score"] for r in rows]
    s_mqm = [r["metrics"]["spearman_mqm"] for r in rows]

    fig, ax = plt.subplots(figsize=(12, 5))
    x = np.arange(len(names))
    w = 0.4
    ax.bar(x - w / 2, s_score, w, label="Spearman ρ vs human score", color="#2b6cb0")
    ax.bar(x + w / 2, [-v for v in s_mqm], w, label="−Spearman ρ vs MQM penalty", color="#c53030")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=30, ha="right")
    ax.axhline(0, color="#000", lw=0.5)
    ax.set_ylabel("Spearman ρ  (higher = stronger agreement)")
    ax.set_title("Comparison — Spearman ρ across all 9 formulas")
    ax.legend()
    ax.grid(True, alpha=0.25, axis="y")
    fig.tight_layout()
    return fig_to_b64(fig)


# ----- HTML rendering -----

CSS = """
* { box-sizing: border-box; }
body {
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
  background: #fafaf7;
  color: #1a202c;
  max-width: 1180px;
  margin: 0 auto;
  padding: 32px 28px 80px;
  line-height: 1.55;
  font-size: 15px;
}
h1 { font-size: 28px; margin: 0 0 4px; letter-spacing: -0.01em; }
h2 { font-size: 22px; margin: 36px 0 12px; border-bottom: 1px solid #cbd5e0; padding-bottom: 6px; }
h3 { font-size: 17px; margin: 18px 0 8px; }
.subtitle { color: #4a5568; margin-bottom: 28px; font-size: 14px; }
.intro { background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 20px 24px; margin-bottom: 28px; }
.intro p { margin: 8px 0; }
.intro code { background: #edf2f7; padding: 1px 5px; border-radius: 3px; font-size: 13px; }
.formula-card {
  background: #fff;
  border: 1px solid #e2e8f0;
  border-radius: 12px;
  padding: 26px 30px;
  margin-bottom: 26px;
  box-shadow: 0 1px 2px rgba(0,0,0,0.03);
}
.formula-card h2 { margin-top: 0; border: none; padding: 0; font-size: 21px; color: #2d3748; }
.formula-card .math {
  background: #f7fafc;
  padding: 16px 20px;
  border-left: 3px solid #2b6cb0;
  border-radius: 4px;
  margin: 12px 0 18px;
  font-size: 16px;
  overflow-x: auto;
}
.uses, .intuition, .note, .weakness { margin: 10px 0; }
.uses strong, .intuition strong, .note strong, .weakness strong { color: #2d3748; }
.uses code { background: #edf2f7; padding: 1px 5px; border-radius: 3px; font-size: 13px; margin-right: 4px; }
.note {
  background: #fffbea;
  border-left: 3px solid #d69e2e;
  padding: 10px 14px;
  border-radius: 4px;
  font-size: 14px;
}
.weakness { color: #4a5568; font-size: 14px; }
table { border-collapse: collapse; width: 100%; margin: 14px 0; font-size: 14px; }
th, td { padding: 8px 12px; text-align: left; border-bottom: 1px solid #e2e8f0; }
th { background: #edf2f7; font-weight: 600; color: #2d3748; }
td.num { font-variant-numeric: tabular-nums; text-align: right; font-family: ui-monospace, Menlo, Consolas, monospace; }
.metrics-table { max-width: 100%; }
.metrics-table td:nth-child(4) { font-size: 13px; max-width: 360px; }
.lvl { display: inline-block; font-weight: 600; font-size: 12px; padding: 2px 8px; border-radius: 10px; background: #edf2f7; color: #2d3748; }
.lvl-detail { display: block; color: #4a5568; font-size: 12.5px; margin-top: 3px; line-height: 1.4; }
.plots { margin: 16px -4px 4px; text-align: center; }
.plots img { width: 100%; max-width: 1080px; border-radius: 6px; }
.compare table { font-size: 13.5px; }
.compare td.num { font-size: 13px; }
.tag {
  display: inline-block;
  font-size: 11px;
  font-weight: 600;
  padding: 2px 8px;
  border-radius: 10px;
  margin-left: 6px;
  vertical-align: middle;
}
.tag-mm { background: #e6fffa; color: #234e52; }
.tag-ab { background: #ebf8ff; color: #2c5282; }
footer { color: #718096; font-size: 12px; margin-top: 40px; text-align: center; }
"""

MATHJAX = """
<script>
window.MathJax = { tex: { inlineMath: [['$','$'],['\\\\(','\\\\)']] } };
</script>
<script async src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-chtml.js"></script>
"""


def fmt_num(x, d=3):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "—"
    return f"{x:.{d}f}"


# Naive baselines on this test set (computed once, hard-coded after sanity-check)
NAIVE_MAE = 20.29   # predict median(score)
NAIVE_RMSE = 24.88  # predict mean(score)
SCORE_STD = 24.90

def assess_corr_score(r):
    """Pearson/Spearman vs human score. Sign should be POSITIVE."""
    if r is None or not np.isfinite(r):
        return ("—", "")
    a = abs(r)
    if r < 0:
        return ("неверный знак", "Корреляция отрицательная — модель работает наоборот. Не доверять.")
    if a < 0.1:
        return ("на уровне случая", "Сигнала почти нет (|r| < 0.1). Доверие низкое.")
    if a < 0.3:
        return ("слабая", "Слабая связь. Лучше случайного, но шум большой.")
    if a < 0.5:
        return ("средняя", "Заметная связь. Уровень простых QE-метрик типа BLEU/chrF на segment-level.")
    if a < 0.7:
        return ("хорошая", "Сильная связь. Уровень нейро-QE метрик (COMET/MetricX).")
    if a < 0.85:
        return ("высокая", "Очень сильная. Близко к state-of-the-art segment-level.")
    return ("очень высокая", "Подозрительно высоко на segment-level — проверить на утечку меток.")

def assess_corr_mqm(r):
    """vs MQM penalty. Sign should be NEGATIVE."""
    if r is None or not np.isfinite(r):
        return ("—", "")
    if r > 0:
        return ("неверный знак", "Положительная корреляция с MQM penalty — больше ошибок ⇒ выше AQI. Сломано.")
    a = abs(r)
    if a < 0.1:
        return ("на уровне случая", "AQI почти не реагирует на ошибки.")
    if a < 0.3:
        return ("слабая", "Слабый сигнал об ошибках.")
    if a < 0.5:
        return ("средняя", "Заметно реагирует на ошибки.")
    if a < 0.7:
        return ("хорошая", "Сильный сигнал об ошибках.")
    if a < 0.85:
        return ("высокая", "Очень сильный сигнал. На segment-level — уже подозрительно.")
    return ("очень высокая", "На segment-level почти всегда означает утечку (например, num_major/num_minor подаются модели на вход).")

def assess_mae(mae, scale_match=True):
    if mae is None or not np.isfinite(mae):
        return ("—", "")
    if not scale_match:
        return ("несопоставимо", f"Шкала AQI не совпадает со score. MAE здесь не интерпретировать (использовать ρ).")
    if mae > NAIVE_MAE - 0.5:
        return ("≥ naive", f"MAE ≥ naive ({NAIVE_MAE:.1f}). Модель не лучше предсказания медианы.")
    if mae > NAIVE_MAE * 0.85:
        return ("чуть лучше naive", f"Незначительно лучше naive ({NAIVE_MAE:.1f}).")
    if mae > 14:
        return ("средне", f"Лучше naive ({NAIVE_MAE:.1f}), но точность ограниченная.")
    if mae > 10:
        return ("хорошо", "Заметно лучше naive baseline.")
    return ("очень хорошо", "Близко к шуму аннотаторов (5–8 пунктов).")

def assess_rmse(rmse, scale_match=True):
    if rmse is None or not np.isfinite(rmse):
        return ("—", "")
    if not scale_match:
        return ("несопоставимо", "Шкала AQI не совпадает со score. RMSE здесь не интерпретировать.")
    if rmse > NAIVE_RMSE - 0.5:
        return ("≥ naive", f"RMSE ≥ naive ({NAIVE_RMSE:.1f}). Модель не лучше mean-предиктора.")
    if rmse > NAIVE_RMSE * 0.85:
        return ("чуть лучше naive", f"Незначительно лучше naive ({NAIVE_RMSE:.1f}).")
    if rmse > 18:
        return ("средне", "Лучше naive, точность средняя.")
    if rmse > 13:
        return ("хорошо", "Заметно лучше naive.")
    return ("очень хорошо", "Близко к шуму.")

def assess_std(std, scale_match=True):
    if std is None or not np.isfinite(std):
        return ("—", "")
    if not scale_match:
        return ("шкала своя", "Формула в собственной шкале — std сравнивать не с чем.")
    ratio = std / SCORE_STD
    if ratio < 0.3:
        return ("сильно сжато", f"std AQI = {ratio:.2f} × std(score). Модель сжимает шкалу — даже идеальная корреляция даст большой MAE.")
    if ratio < 0.5:
        return ("сжато", f"std AQI = {ratio:.2f} × std(score). Заметная компрессия диапазона.")
    if ratio < 0.8:
        return ("умеренно сжато", f"std AQI = {ratio:.2f} × std(score). Лёгкая компрессия (типично для регрессии под MSE).")
    if ratio < 1.3:
        return ("совпадает", f"std AQI ≈ std(score) ({ratio:.2f}×). Шкала разумная.")
    return ("раздуто", f"std AQI = {ratio:.2f} × std(score). Модель преувеличивает разброс.")


def render_formula_section(rec):
    m = rec["metrics"]
    scale_tag = (
        '<span class="tag tag-mm">min-max scale</span>' if rec["scale"] == "minmax"
        else '<span class="tag tag-ab">absolute scale</span>'
    )
    note_html = f'<div class="note"><strong>Оговорка:</strong> {rec["note"]}</div>' if rec.get("note") else ""

    scale_match = (rec["scale"] == "absolute")
    a_ps = assess_corr_score(m["pearson_score"])
    a_ss = assess_corr_score(m["spearman_score"])
    a_pm = assess_corr_mqm(m["pearson_mqm"])
    a_sm = assess_corr_mqm(m["spearman_mqm"])
    a_mae = assess_mae(m["mae_score"], scale_match=scale_match)
    a_rmse = assess_rmse(m["rmse_score"], scale_match=scale_match)
    a_std = assess_std(m["aqi_std"], scale_match=scale_match)

    def cell(level, text):
        return f'<td><span class="lvl">{level}</span><br><span class="lvl-detail">{text}</span></td>'

    metrics_table = f"""
    <table class="metrics-table">
      <thead><tr><th>Показатель</th><th>Значение</th><th>Что это</th><th>Оценка и доверие</th></tr></thead>
      <tbody>
        <tr><td>Pearson r vs human score</td><td class="num">{fmt_num(m['pearson_score'])}</td><td>Линейная корреляция со <code>score</code>.</td>{cell(*a_ps)}</tr>
        <tr><td>Spearman ρ vs human score</td><td class="num">{fmt_num(m['spearman_score'])}</td><td>Ранговая корреляция; устойчива к нелинейностям.</td>{cell(*a_ss)}</tr>
        <tr><td>Pearson r vs MQM penalty</td><td class="num">{fmt_num(m['pearson_mqm'])}</td><td>Линейная корреляция с <code>5·num_major + num_minor</code>. Должна быть отрицательной.</td>{cell(*a_pm)}</tr>
        <tr><td>Spearman ρ vs MQM penalty</td><td class="num">{fmt_num(m['spearman_mqm'])}</td><td>Ранговая корреляция с MQM penalty. Должна быть отрицательной.</td>{cell(*a_sm)}</tr>
        <tr><td>MAE vs human score</td><td class="num">{fmt_num(m['mae_score'], 2)}</td><td>Средняя абс. разница AQI и <code>score</code>. Naive baseline (предсказание медианы) = 20.29.</td>{cell(*a_mae)}</tr>
        <tr><td>RMSE vs human score</td><td class="num">{fmt_num(m['rmse_score'], 2)}</td><td>Корень из MSE. Naive baseline (предсказание среднего) = 24.88.</td>{cell(*a_rmse)}</tr>
        <tr><td>AQI mean / std</td><td class="num">{fmt_num(m['aqi_mean'], 2)} / {fmt_num(m['aqi_std'], 2)}</td><td>Стат. предсказаний. score: mean=74.15, std=24.90.</td>{cell(*a_std)}</tr>
        <tr><td>AQI min / max</td><td class="num">{fmt_num(m['aqi_min'], 2)} / {fmt_num(m['aqi_max'], 2)}</td><td>Диапазон. score: 0–100.</td><td>—</td></tr>
      </tbody>
    </table>
    """

    uses_html = " ".join(f"<code>{u}</code>" for u in rec["uses"])
    weakness = (
        "<strong>Слабые места:</strong> min-max нормализация делает скор зависимым "
        "от состава тестового набора — те же сегменты, прогнанные в другой "
        "выборке, получат другой AQI."
    ) if rec["scale"] == "minmax" else (
        "<strong>Слабые места:</strong> линейная сумма не штрафует асимметрию между "
        "метриками — высокий вклад одной метрики компенсирует низкое значение другой."
    )

    return f"""
    <section class="formula-card" id="{rec['anchor']}">
      <h2>{rec['id']} {scale_tag}</h2>
      <div class="math">$$ {rec['latex']} $$</div>
      <div class="uses"><strong>Использует:</strong> {uses_html} <br>
        <strong>Не использует:</strong> MQM penalty, человеческий score (требование задачи).</div>
      <div class="intuition"><strong>Что ловит:</strong> {rec['intuition']}</div>
      {note_html}
      <h3>Метрики на 600_merged_test (n={rec['n']})</h3>
      {metrics_table}
      <h3>Графики</h3>
      <div class="plots"><img src="data:image/png;base64,{rec['plot_b64']}" alt="plots {rec['id']}"></div>
      <div class="weakness">{weakness}</div>
    </section>
    """


def render_comparison(rows, bar_b64):
    # sort by Spearman vs score desc
    by_score = sorted(rows, key=lambda r: -(r["metrics"]["spearman_score"] or -1))
    by_mqm = sorted(rows, key=lambda r: (r["metrics"]["spearman_mqm"] if r["metrics"]["spearman_mqm"] is not None else 1))

    def build_table(rs, key, label):
        head = f"""
        <table>
          <thead><tr>
            <th>#</th><th>Формула</th>
            <th>Pearson vs score</th><th>Spearman vs score</th>
            <th>Pearson vs MQM</th><th>Spearman vs MQM</th>
            <th>MAE</th><th>RMSE</th>
          </tr></thead><tbody>
        """
        body = ""
        for i, r in enumerate(rs, 1):
            mm = r["metrics"]
            body += f"""<tr>
              <td>{i}</td>
              <td><a href="#{r['anchor']}">{r['id']}</a></td>
              <td class="num">{fmt_num(mm['pearson_score'])}</td>
              <td class="num">{fmt_num(mm['spearman_score'])}</td>
              <td class="num">{fmt_num(mm['pearson_mqm'])}</td>
              <td class="num">{fmt_num(mm['spearman_mqm'])}</td>
              <td class="num">{fmt_num(mm['mae_score'], 2)}</td>
              <td class="num">{fmt_num(mm['rmse_score'], 2)}</td>
            </tr>"""
        return f"<h3>{label}</h3>" + head + body + "</tbody></table>"

    return f"""
    <section class="compare">
      <h2>Сравнение всех 9 формул</h2>
      <p>Ранжированные таблицы и общая bar chart. Spearman ρ — главная метрика для AQI как
      ранжирующего скоринга; MAE/RMSE имеют смысл только для формул в абсолютной шкале [0, 100].</p>
      {build_table(by_score, 'spearman_score', 'Сортировка по Spearman ρ vs human score (по убыванию)')}
      {build_table(by_mqm, 'spearman_mqm', 'Сортировка по Spearman ρ vs MQM penalty (по возрастанию — корреляция должна быть отрицательной)')}
      <h3>Общий bar chart</h3>
      <div class="plots"><img src="data:image/png;base64,{bar_b64}" alt="comparison bar"></div>
    </section>
    """


def render_intro(n_kept, n_dropped):
    return f"""
    <div class="intro">
      <p><strong>AQI (Automatic Quality Index)</strong> — скалярный скор качества MT-сегмента,
      собираемый из набора метрик. Этот отчёт оценивает <strong>9 closed-form формул</strong>
      из <code>formulas_comp/AQI_FORMULAS_EXTRACTED.md §1.1–1.2</code>, которые
      <strong>не используют MQM или человеческий скор</strong> в самой формуле, и сравнивает
      их предсказания с целевыми <code>score</code> (человеческая оценка) и
      <code>mqm_penalty = 5·num_major + 1·num_minor</code> на тест-сете
      <code>600_merged_test.csv</code>.</p>

      <p><strong>Входные метрики (6):</strong>
      <code>bert_xxl_f1</code>, <code>chrf</code>, <code>cometkiwi_xxl</code>,
      <code>metricx_hybrid_xxl</code>, <code>ter</code>, <code>xcomet</code>.</p>

      <p><strong>Преобразования направления:</strong> MetricX и TER — это error-метрики
      (lower=better), поэтому переворачиваются в quality-направление:
      <code>mx_quality = 1 − metricx/25</code>, <code>ter_inv = 1 − ter/100</code>.</p>

      <p><strong>Две шкалы.</strong>
      <span class="tag tag-mm">min-max scale</span> — формулы из §1.1 (legacy) min-max
      нормализуют каждую фичу на текущем тест-сете в [0, 1] (<code>*_n</code>), результат
      зависит от состава выборки.
      <span class="tag tag-ab">absolute scale</span> — формулы F2–F8 работают над
      <code>*100</code>-формами и дают абсолютную шкалу [0, 100].</p>

      <p><strong>Сэмпл:</strong> 600 сегментов − {n_dropped} с NaN по метрикам = <strong>n = {n_kept}</strong>.</p>

      <h3 style="margin-top:18px">Как читать корреляции и метрики ошибки</h3>

      <p><strong>Pearson r</strong> — линейная корреляция. Считается так: для каждого сегмента
      берутся пары (AQI, score), считается насколько они движутся вместе по прямой линии.
      Значение ∈ [−1, +1]. Чувствителен к выбросам и нелинейной шкале — если AQI логарифмически
      связан со score, Pearson занизит реальную силу связи.</p>

      <p><strong>Spearman ρ</strong> — ранговая корреляция. Заменяет значения их рангами
      (1, 2, 3, …) и считает Pearson по рангам. Не зависит от шкалы — важен только порядок
      сегментов. Для AQI как <em>скоринга</em> (хочется упорядочить переводы по качеству) это
      главная метрика. Значение ∈ [−1, +1].</p>

      <p><strong>Знак корреляции:</strong></p>
      <ul>
        <li>vs <code>score</code> (человеческая оценка): должен быть <strong>положительным</strong> — выше AQI ⇒ выше score.</li>
        <li>vs <code>mqm_penalty</code> (штраф за ошибки): должен быть <strong>отрицательным</strong> — больше ошибок ⇒ ниже AQI.</li>
        <li>Неверный знак = формула работает наоборот, доверять нельзя.</li>
      </ul>

      <p><strong>Нормы для AQI на segment-level WMT:</strong></p>
      <table style="max-width: 720px">
        <thead><tr><th>|r| или |ρ|</th><th>Уровень</th><th>Контекст</th></tr></thead>
        <tbody>
          <tr><td>< 0.10</td><td>на уровне случая</td><td>Сигнала нет.</td></tr>
          <tr><td>0.10–0.30</td><td>слабая</td><td>Шум большой. Уровень BLEU vs human на segment-level.</td></tr>
          <tr><td>0.30–0.50</td><td>средняя</td><td>Уровень chrF / простых QE-метрик.</td></tr>
          <tr><td>0.50–0.70</td><td>хорошая</td><td>Уровень нейро-QE (COMET, MetricX) и хороших комбинаций.</td></tr>
          <tr><td>0.70–0.85</td><td>высокая</td><td>State-of-the-art segment-level.</td></tr>
          <tr><td>> 0.85</td><td>очень высокая</td><td>Подозрительно — почти всегда означает утечку меток.</td></tr>
        </tbody>
      </table>

      <p>Эти пороги — для <em>segment-level</em> (один сегмент = одна точка). На <em>system-level</em>
      (один балл на систему) нормы выше: 0.85+ обычное дело. У нас — segment-level, n={n_kept}.</p>

      <p><strong>MAE (Mean Absolute Error)</strong> — средняя абсолютная разница между AQI и
      <code>score</code> в пунктах. Имеет смысл только если AQI в той же шкале [0, 100]. Naive
      baseline: предсказывать медиану (= 80) для всех — даёт <strong>MAE = 20.29</strong>. Любой
      MAE ≥ 20 значит: модель не лучше предсказания "одно число для всех".</p>

      <p><strong>RMSE</strong> — корень из среднеквадратичной ошибки. Сильнее штрафует крупные
      промахи, чем MAE. Naive baseline (предсказывать среднее = 74.15): <strong>RMSE = 24.88</strong>
      (= std(score)).</p>

      <p><strong>AQI std</strong> — стандартное отклонение предсказаний. score std = 24.90.
      Если std(AQI) сильно меньше — модель сжимает шкалу: даже с идеальной корреляцией
      будет большой MAE. Если AQI всегда около 70 — это плохой признак, даже когда корреляции
      выглядят прилично.</p>

      <p><strong>Что такое "доверие" к числу.</strong> Корреляция на n=583 имеет confidence
      interval ±~0.04 при ρ ~ 0.5 (95% CI). Разница между ρ = 0.50 и ρ = 0.53 не значима.
      Разница между ρ = 0.30 и ρ = 0.50 — значима.</p>
    </div>
    """


def render_html(rows, bar_b64, n_kept, n_dropped):
    formula_blocks = "\n".join(render_formula_section(r) for r in rows)
    return f"""<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="utf-8">
<title>AQI closed-form formulas — отчёт (без MQM/human)</title>
<style>{CSS}</style>
{MATHJAX}
</head>
<body>
<h1>AQI closed-form формулы — оценка на 600_merged_test</h1>
<div class="subtitle">Только формулы, не зависящие от MQM и человеческого score. Источник — formulas_comp/AQI_FORMULAS_EXTRACTED.md §1.1–1.2.</div>
{render_intro(n_kept, n_dropped)}
{formula_blocks}
{render_comparison(rows, bar_b64)}
<footer>Сгенерировано <code>analysis/aqi_closed_form_report.py</code>.</footer>
</body>
</html>
"""


# ----- main -----

def main():
    df_raw = pd.read_csv(TEST_CSV)
    n_total = len(df_raw)
    df = df_raw.dropna(subset=FEAT_COLS).reset_index(drop=True)
    n_kept = len(df)
    n_dropped = n_total - n_kept

    feat = prep_features(df)
    score = df["score"]
    mqm = 5.0 * df["num_major"] + 1.0 * df["num_minor"]

    rows = []
    for spec in FORMULAS:
        aqi = spec["fn"](feat)
        if not isinstance(aqi, pd.Series):
            aqi = pd.Series(aqi, index=df.index)
        metrics = evaluate_one(aqi, score, mqm)
        plot_b64 = make_formula_plots(spec["id"], aqi, score, mqm)
        rec = dict(spec)
        rec["metrics"] = metrics
        rec["plot_b64"] = plot_b64
        rec["n"] = n_kept
        rec["anchor"] = spec["id"].lower().replace(" ", "-").replace("(", "").replace(")", "").replace(".", "")
        rows.append(rec)

    bar_b64 = make_comparison_bar(rows)

    html = render_html(rows, bar_b64, n_kept, n_dropped)
    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(html, encoding="utf-8")
    print(f"wrote {OUT_HTML}  ({len(html):,} bytes, n={n_kept}, dropped={n_dropped})")

    # also print a tiny console summary
    print()
    print(f"{'formula':<28} {'r_score':>8} {'ρ_score':>8} {'r_mqm':>8} {'ρ_mqm':>8}")
    for r in rows:
        m = r["metrics"]
        print(f"{r['id']:<28} {m['pearson_score']:>8.3f} {m['spearman_score']:>8.3f} {m['pearson_mqm']:>8.3f} {m['spearman_mqm']:>8.3f}")


if __name__ == "__main__":
    main()
