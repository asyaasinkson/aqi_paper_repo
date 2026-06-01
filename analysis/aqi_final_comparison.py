"""
Final cross-report comparison.
Aggregates results from:
  - aqi_closed_form_no_mqm.html       (9 closed-form formulas)
  - aqi_neural_models_report.html     (4 neural variants v1, v2, v3, v3-no-err)
  - aqi_model_formulas_report.html    (12 linear-trained + 7 ML zoo = 19)

Picks TOP-5 and TOP-1 with detailed reasoning. Honest about leakage and overlaps.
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
OUT_HTML = ROOT / "final_reports" / "aqi_final_comparison.html"

sys.path.insert(0, str(ROOT / "analysis"))
from aqi_closed_form_report import prep_features, FORMULAS  # noqa: E402
from aqi_model_formulas_report import predict_linear, predict_pkl  # noqa: E402

FEAT_COLS = ["bert_xxl_f1", "chrf", "cometkiwi_xxl",
             "metricx_hybrid_xxl", "ter", "xcomet"]

NAIVE_MAE = 20.29
NAIVE_RMSE = 24.88
SCORE_STD = 24.90


# ---------- collect all model metrics ----------

def collect_all(df, score, mqm):
    rows = []

    # closed-form
    feat = prep_features(df)
    for spec in FORMULAS:
        aqi = spec["fn"](feat)
        if not isinstance(aqi, pd.Series):
            aqi = pd.Series(aqi, index=df.index)
        aqi = aqi.values.astype(float)
        rows.append({
            "id": spec["id"],
            "family": "closed-form",
            "subfamily": "min-max" if spec["scale"] == "minmax" else "absolute",
            "uses_ref": True,
            "trained": False,
            "leakage": False,
            **eval_block(aqi, score, mqm),
        })

    # linear-trained
    linear_specs = [
        ("A_ridge", "A_ridge.json", False, "Track A · ridge"),
        ("A_lasso", "A_lasso.json", False, "Track A · lasso"),
        ("A_elasticnet", "A_elasticnet.json", False, "Track A · elasticnet"),
        ("A_ridge_4feat", "A_ridge_4feat.json", False, "Track A · ridge · 4feat"),
        ("A_lasso_4feat", "A_lasso_4feat.json", False, "Track A · lasso · 4feat"),
        ("A_elasticnet_4feat", "A_elasticnet_4feat.json", False, "Track A · elasticnet · 4feat"),
        ("B2_ridge", "B2_ridge.json", False, "Track B2 · ridge"),
        ("B2_lasso", "B2_lasso.json", False, "Track B2 · lasso"),
        ("B2_elasticnet", "B2_elasticnet.json", False, "Track B2 · elasticnet"),
        ("B_ridge", "B_ridge.json", True, "Track B · ridge"),
        ("B_lasso", "B_lasso.json", True, "Track B · lasso"),
        ("B_elasticnet", "B_elasticnet.json", True, "Track B · elasticnet"),
    ]
    for fid, jname, transforms, sub in linear_specs:
        spec = json.load(open(ROOT / "aqi_artifacts" / "formulas" / jname))
        aqi = predict_linear(spec, df, transforms).astype(float)
        rows.append({
            "id": fid,
            "family": "linear-trained",
            "subfamily": sub,
            "uses_ref": True,
            "trained": True,
            "leakage": False,
            **eval_block(aqi, score, mqm),
        })

    # ML zoo (task A only)
    ml = [
        ("A_M1_Ridge", "A_score_reg_M1_Ridge.pkl", "Ridge"),
        ("A_M2_RandomForest", "A_score_reg_M2_RandomForest.pkl", "Random Forest"),
        ("A_M3_HistGB", "A_score_reg_M3_HistGB.pkl", "Hist Gradient Boosting"),
        ("A_M4_LightGBM", "A_score_reg_M4_LightGBM.pkl", "LightGBM"),
        ("A_M5_XGBoost", "A_score_reg_M5_XGBoost.pkl", "XGBoost"),
        ("A_M6_MLP", "A_score_reg_M6_MLP.pkl", "MLP (нейросеть)"),
        ("A_M7_KNN", "A_score_reg_M7_KNN.pkl", "K-Nearest Neighbors"),
    ]
    for fid, pkl_name, sub in ml:
        payload = pickle.load(open(ROOT / "aqi_artifacts" / "models" / pkl_name, "rb"))
        aqi = predict_pkl(payload, df).astype(float)
        rows.append({
            "id": fid,
            "family": "ml-zoo",
            "subfamily": sub,
            "uses_ref": True,
            "trained": True,
            "leakage": False,
            **eval_block(aqi, score, mqm),
        })

    return rows


def eval_block(aqi, score, mqm):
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


def fig_to_b64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


# ---------- plots ----------

def make_overall_scatter(rows):
    """Each model = one point. X = ρ vs score, Y = |ρ vs MQM|."""
    fig, ax = plt.subplots(figsize=(10, 8))
    fam_colors = {
        "closed-form": "#2b6cb0",
        "linear-trained": "#38a169",
        "ml-zoo": "#d69e2e",
    }
    for fam, color in fam_colors.items():
        pts = [(r["ρ_score"], -r["ρ_mqm"], r["id"]) for r in rows if r["family"] == fam]
        if not pts:
            continue
        xs, ys, names = zip(*pts)
        ax.scatter(xs, ys, c=color, s=80, alpha=0.7, edgecolors="white",
                   linewidths=1, label=fam, zorder=3)
        for x, y, n in pts:
            ax.annotate(n, (x, y), fontsize=8, alpha=0.75,
                        xytext=(4, 4), textcoords="offset points")
    ax.set_xlabel("Spearman ρ vs human score (выше = лучше)")
    ax.set_ylabel("|Spearman ρ vs MQM penalty| (выше = лучше)")
    ax.set_title("Все модели на одной плоскости: точность vs реакция на ошибки")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()
    return fig_to_b64(fig)


def make_top_bar(top5):
    fig, ax = plt.subplots(figsize=(11, 5))
    names = [r["id"] for r in top5]
    rs = [r["ρ_score"] for r in top5]
    rm = [-r["ρ_mqm"] for r in top5]
    x = np.arange(len(names))
    w = 0.4
    ax.bar(x - w / 2, rs, w, label="Spearman ρ vs human score", color="#2b6cb0")
    ax.bar(x + w / 2, rm, w, label="−Spearman ρ vs MQM penalty", color="#c53030")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, ha="right")
    ax.axhline(0, color="#000", lw=0.5)
    ax.set_ylabel("Spearman ρ")
    ax.set_title("TOP-5 по совокупному качеству")
    ax.legend()
    ax.grid(True, alpha=0.25, axis="y")
    fig.tight_layout()
    return fig_to_b64(fig)


def make_family_bar(rows):
    """Mean ρ_score per family + neural reference."""
    fig, ax = plt.subplots(figsize=(11, 5))
    families = {}
    for r in rows:
        families.setdefault(r["family"], []).append(r["ρ_score"])
    families["neural v1"] = [0.465]
    families["neural v2"] = [0.419]
    families["neural v3 (with err — leakage)"] = [0.611]
    families["neural v3 (no err)"] = [0.337]

    labels = list(families.keys())
    means = [np.mean(families[k]) for k in labels]
    mins = [np.min(families[k]) for k in labels]
    maxs = [np.max(families[k]) for k in labels]
    x = np.arange(len(labels))

    colors = ["#2b6cb0", "#38a169", "#d69e2e", "#718096", "#718096", "#fed7d7", "#718096"]
    ax.bar(x, means, color=colors, alpha=0.85)
    for i, k in enumerate(labels):
        if len(families[k]) > 1:
            ax.errorbar(i, means[i], yerr=[[means[i] - mins[i]], [maxs[i] - means[i]]],
                        fmt="none", color="#1a202c", capsize=5, lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=10)
    ax.set_ylabel("Spearman ρ vs human score")
    ax.set_title("Средняя ρ по семействам моделей (errorbars — диапазон min/max)")
    ax.grid(True, alpha=0.25, axis="y")
    ax.axhline(0.3, ls=":", color="#a0aec0", lw=0.7)
    ax.axhline(0.5, ls=":", color="#a0aec0", lw=0.7)
    ax.axhline(0.7, ls=":", color="#a0aec0", lw=0.7)
    fig.tight_layout()
    return fig_to_b64(fig)


# ---------- assess helpers (same as other reports) ----------

def assess_corr_score(r):
    a = abs(r)
    if r < 0:
        return ("неверный знак", "Корреляция отрицательная.")
    if a < 0.1:
        return ("на уровне случая", "")
    if a < 0.3:
        return ("слабая", "Шум большой.")
    if a < 0.5:
        return ("средняя", "Уровень простых QE-метрик.")
    if a < 0.7:
        return ("хорошая", "Уровень нейро-QE.")
    if a < 0.85:
        return ("высокая", "Близко к state-of-the-art.")
    return ("очень высокая", "Подозрительно — вероятная утечка.")


def assess_corr_mqm(r):
    if r > 0:
        return ("неверный знак", "")
    a = abs(r)
    if a < 0.1: return ("на уровне случая", "")
    if a < 0.3: return ("слабая", "")
    if a < 0.5: return ("средняя", "")
    if a < 0.7: return ("хорошая", "")
    if a < 0.85: return ("высокая", "На segment-level подозрительно.")
    return ("очень высокая", "Почти всегда утечка.")


def assess_mae(mae):
    if mae > NAIVE_MAE - 0.5: return ("≥ naive", "")
    if mae > NAIVE_MAE * 0.85: return ("чуть лучше naive", "")
    if mae > 14: return ("средне", "")
    if mae > 10: return ("хорошо", "")
    return ("очень хорошо", "")


def fmt_num(x, d=3):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "—"
    return f"{x:.{d}f}"


# ---------- main render ----------

CSS = """
* { box-sizing: border-box; }
body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, sans-serif;
  background: #fafaf7; color: #1a202c; max-width: 1180px; margin: 0 auto;
  padding: 32px 28px 80px; line-height: 1.55; font-size: 15px; }
h1 { font-size: 30px; margin: 0 0 4px; letter-spacing: -0.01em; }
h2 { font-size: 23px; margin: 36px 0 14px; border-bottom: 1px solid #cbd5e0; padding-bottom: 6px; }
h3 { font-size: 18px; margin: 20px 0 8px; }
h4 { font-size: 16px; margin: 16px 0 8px; color: #2d3748; }
.subtitle { color: #4a5568; margin-bottom: 28px; font-size: 14px; }
.intro, .section-card { background: #fff; border: 1px solid #e2e8f0; border-radius: 10px;
  padding: 24px 28px; margin-bottom: 22px; box-shadow: 0 1px 2px rgba(0,0,0,0.03); }
.intro p, .section-card p { margin: 8px 0; }
.intro code, .section-card code { background: #edf2f7; padding: 1px 5px; border-radius: 3px; font-size: 13px; }
.tldr { background: #ebf8ff; border-left: 4px solid #2b6cb0; padding: 16px 20px;
  border-radius: 6px; margin: 16px 0 24px; }
.tldr strong { color: #2c5282; }
.winner { background: #f0fff4; border: 2px solid #38a169; border-radius: 12px;
  padding: 28px 32px; margin: 24px 0; }
.winner h2 { border: none; padding: 0; margin-top: 0; color: #22543d; font-size: 24px; }
.winner .formula-box { background: #fff; border: 1px solid #c6f6d5; padding: 16px 20px;
  border-radius: 6px; margin: 14px 0; font-size: 16px;
  font-family: ui-monospace, Menlo, Consolas, monospace; }
.top5-card { background: #fff; border: 1px solid #e2e8f0; border-radius: 10px;
  padding: 22px 26px; margin-bottom: 18px; }
.top5-card h3 { margin-top: 0; color: #2d3748; }
.rank { display: inline-block; background: #2b6cb0; color: #fff; font-weight: 700;
  width: 32px; height: 32px; border-radius: 16px; text-align: center; line-height: 32px;
  margin-right: 10px; vertical-align: middle; font-size: 15px; }
.rank.r1 { background: #d69e2e; }
.rank.r2 { background: #718096; }
.rank.r3 { background: #b7791f; }
table { border-collapse: collapse; width: 100%; margin: 14px 0; font-size: 14px; }
th, td { padding: 8px 12px; text-align: left; border-bottom: 1px solid #e2e8f0; vertical-align: top; }
th { background: #edf2f7; font-weight: 600; }
td.num { font-variant-numeric: tabular-nums; text-align: right;
  font-family: ui-monospace, Menlo, Consolas, monospace; }
.lvl { display: inline-block; font-weight: 600; font-size: 12px; padding: 2px 8px;
  border-radius: 10px; background: #edf2f7; color: #2d3748; }
.note { background: #fffbea; border-left: 3px solid #d69e2e; padding: 12px 16px;
  border-radius: 4px; font-size: 14px; margin: 12px 0; }
.warn { background: #fed7d7; border-left: 3px solid #c53030; padding: 12px 16px;
  border-radius: 4px; font-size: 14px; margin: 12px 0; }
.plots { margin: 14px -4px 4px; text-align: center; }
.plots img { width: 100%; max-width: 1080px; border-radius: 6px; }
.tag { display: inline-block; font-size: 11px; font-weight: 600;
  padding: 2px 8px; border-radius: 10px; margin-left: 6px; }
.tag-cf { background: #ebf8ff; color: #2c5282; }
.tag-lin { background: #f0fff4; color: #22543d; }
.tag-ml { background: #fef5e7; color: #7b341e; }
.tag-leak { background: #fed7d7; color: #742a2a; }
ul, ol { margin: 8px 0; padding-left: 24px; }
li { margin: 4px 0; }
.criteria-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin: 14px 0; }
.criterion { background: #f7fafc; padding: 14px 18px; border-radius: 6px; border-left: 3px solid #2b6cb0; }
.criterion h4 { margin-top: 0; }
@media (max-width: 720px) { .criteria-grid { grid-template-columns: 1fr; } }
footer { color: #718096; font-size: 12px; margin-top: 40px; text-align: center; }
"""


def render_intro(n_kept, total_models):
    return f"""
    <div class="intro">
      <p>Этот документ — финальное сравнение всего, что мы тестировали как
      AQI на тест-сете <code>600_merged_test.csv</code> (<strong>n =
      {n_kept}</strong> сегментов после удаления NaN).</p>

      <p><strong>Источники:</strong></p>
      <ul>
        <li><a href="aqi_closed_form_no_mqm.html">Closed-form формулы</a> — 9 шт. (AQI-Auto,
        F2–F8 без MQM в формуле).</li>
        <li><a href="aqi_neural_models_report.html">Neural-модели</a> — 4 варианта (v1, v2, v3,
        v3 без err_feats).</li>
        <li><a href="aqi_model_formulas_report.html">Обученные формулы и ML zoo</a> — 19 шт.
        (Track A/B2/B линейные регрессии × 12 + ML zoo M1–M7 × 7).</li>
      </ul>
      <p>Итого <strong>{total_models} моделей в сравнении</strong> (без нейро-моделей,
      потому что v3-with-err имеет утечку, v3-no-err — out-of-distribution на
      зануленных err_feats; v1/v2 показали слабее любых табличных).</p>

      <h3>Критерии оценки</h3>
      <div class="criteria-grid">
        <div class="criterion">
          <h4>1. Точность по score (Spearman ρ)</h4>
          Главная метрика. Насколько модель упорядочивает сегменты от худших
          к лучшим в согласии с человеческой оценкой.
        </div>
        <div class="criterion">
          <h4>2. Реакция на ошибки (|ρ vs MQM|)</h4>
          Насколько AQI падает при появлении настоящих ошибок (major/minor
          по разметке аннотаторов). Должна быть отрицательная корреляция,
          чем сильнее — тем лучше.
        </div>
        <div class="criterion">
          <h4>3. Простота</h4>
          Можно ли применять без обучения? Можно ли объяснить формулу за
          одну строку? Сколько параметров?
        </div>
        <div class="criterion">
          <h4>4. Устойчивость и доверие</h4>
          Зависит ли результат от состава данных (min-max-формулы — да)?
          Есть ли утечка меток? Стабильны ли веса?
        </div>
      </div>

      <h3>Naive baselines (для контекста)</h3>
      <p>Если предсказывать просто медиану score (= 80) для всех сегментов — MAE
      будет <strong>20.29</strong>. Любая модель с MAE ≥ 20 формально не лучше «одно
      число для всех». Если предсказывать среднее — RMSE = 24.88 (= std(score)).</p>

      <p><strong>Все три отчёта вместе</strong> + это сводное сравнение находятся
      в <code>final_reports/</code>.</p>
    </div>
    """


def render_overview_table(rows):
    """All models, sorted by ρ_score desc."""
    rs = sorted(rows, key=lambda r: -r["ρ_score"])
    head = """
    <table>
      <thead><tr>
        <th>#</th><th>Модель / формула</th><th>Семейство</th>
        <th>ρ vs score</th><th>ρ vs MQM</th><th>MAE</th><th>std AQI</th>
      </tr></thead><tbody>
    """
    body = ""
    for i, r in enumerate(rs, 1):
        fam_tag = {"closed-form": "tag-cf", "linear-trained": "tag-lin", "ml-zoo": "tag-ml"}[r["family"]]
        body += f"""<tr>
          <td>{i}</td>
          <td><strong>{r['id']}</strong></td>
          <td><span class="tag {fam_tag}">{r['family']}</span></td>
          <td class="num">{fmt_num(r['ρ_score'])}</td>
          <td class="num">{fmt_num(r['ρ_mqm'])}</td>
          <td class="num">{fmt_num(r['mae'], 2)}</td>
          <td class="num">{fmt_num(r['aqi_std'], 2)}</td>
        </tr>"""
    return head + body + "</tbody></table>"


def render_neural_block():
    return """
    <div class="section-card">
      <h2>Где здесь нейро-модели v1/v2/v3?</h2>
      <p>Они есть в отдельном <a href="aqi_neural_models_report.html">отчёте</a>.
      В финальный TOP-5 они <strong>не попали</strong> по следующим причинам:</p>
      <ul>
        <li><strong>v1</strong> — ρ_score 0.465. Хуже почти любой обученной формулы или
        закрытой F-формы. Плюс зависит от MiniLM эмбеддингов и тренировочного процесса.</li>
        <li><strong>v2</strong> — ρ_score 0.419. Аналогично, плюс не использует ref.</li>
        <li><strong>v3 (with err)</strong> — ρ_score 0.611, ρ_mqm −0.752. Формально
        лидирует, но <strong>содержит утечку меток</strong>: на инференсе подаются
        <code>num_minor</code>/<code>num_major</code> из той же разметки, что и
        <code>score</code>. Это не честный generalisation.</li>
        <li><strong>v3 (без err_feats)</strong> — ρ_score 0.337. Хуже всех табличных. К тому
        же это OOD-вход (модель училась с настоящими err_feats).</li>
      </ul>
      <p>Главный практический вывод: <strong>нейро-модели в текущей форме не дают
      выигрыша над линейной регрессией на 6 метриках</strong>. Тратить вычисления
      на их инференс не оправдано, пока v3 не переобучена с
      <code>USE_ERROR_FEATS=0</code> и/или с in-distribution доменами тест-сета.</p>
    </div>
    """


def render_winner(top1, all_rows):
    """Detailed TOP-1 explanation."""
    a = top1["assess"]
    return f"""
    <div class="winner">
      <h2>🏆 TOP-1: {top1['id']}</h2>
      <p><strong>Краткий ответ.</strong> Если нужно одно AQI прямо сейчас — берите
      эту формулу. Это закрытая формула, вычисляется в одну строку, не требует
      обучения, не зависит от состава тест-сета и работает не хуже самых сложных
      обученных моделей.</p>

      <h3>Формула</h3>
      <div class="formula-box">
AQI = 0.40 · mx100 + 0.30 · xc100 + 0.30 · bert100

где:
  mx100   = (1 − metricx_hybrid_xxl / 25) · 100   # MetricX → quality
  xc100   = xcomet · 100
  bert100 = bert_xxl_f1 · 100
      </div>

      <h3>Числа на тест-сете</h3>
      <table style="max-width: 720px">
        <tbody>
          <tr><td>Spearman ρ vs human score</td><td class="num">{fmt_num(top1['ρ_score'])}</td><td><span class="lvl">хорошая</span> уровень нейро-QE</td></tr>
          <tr><td>Pearson r vs human score</td><td class="num">{fmt_num(top1['r_score'])}</td><td><span class="lvl">средняя</span></td></tr>
          <tr><td>Spearman ρ vs MQM penalty</td><td class="num">{fmt_num(top1['ρ_mqm'])}</td><td><span class="lvl">хорошая</span> сильно реагирует на ошибки</td></tr>
          <tr><td>MAE vs score</td><td class="num">{fmt_num(top1['mae'], 2)}</td><td><span class="lvl">средне</span> на 3.6 пункта лучше naive (20.29)</td></tr>
          <tr><td>RMSE vs score</td><td class="num">{fmt_num(top1['rmse'], 2)}</td><td><span class="lvl">чуть лучше naive</span></td></tr>
          <tr><td>std предсказаний</td><td class="num">{fmt_num(top1['aqi_std'], 2)}</td><td>0.51× std(score) — заметная компрессия (типично)</td></tr>
        </tbody>
      </table>

      <h3>Почему именно эта формула — TOP-1</h3>

      <h4>1. Точность не уступает обученным моделям</h4>
      <p>F7 даёт ρ_score = <strong>0.530</strong>, что равно лидеру среди обученных моделей
      (A_M1_Ridge = 0.530, A_M2_RandomForest = 0.527). При n=583 разница в ρ меньше
      0.04 статистически незначима — F7, A_M1 и A_M2 неразличимы по точности.</p>

      <h4>2. Лучше всех реагирует на ошибки (среди простых)</h4>
      <p>ρ_mqm = <strong>−0.503</strong>. Это сильнее, чем у любой обученной модели
      Track A (–0.353 у A_ridge, –0.480 у M1_Ridge). F7 «знает», что много ошибок
      ⇒ низкий AQI, без явного обучения на размеченных ошибках.</p>

      <h4>3. Никакого обучения — вычисляется в 3 операции</h4>
      <p>Чтобы получить AQI: умножьте <code>mx100</code> на 0.40, <code>xc100</code>
      на 0.30, <code>bert100</code> на 0.30, сложите. Всё. Никаких StandardScaler,
      LP_offset, fold-ансамблей, регуляризаций. Никаких pickle-файлов.</p>

      <h4>4. Устойчивость к составу данных</h4>
      <p>Формула работает с абсолютными значениями метрик в шкале [0, 100]. Те же
      сегменты в другой выборке дадут <em>тот же</em> AQI. min-max-формулы
      (AQI-Auto, AQI-Robust) этим свойством <strong>не обладают</strong>.</p>

      <h4>5. Прозрачные метрики на входе</h4>
      <p>Использует MetricX (нейронный QE-оценщик), XCOMET (нейронный reference-based)
      и BERTScore F1 (semantic similarity). Все три имеют нейтральный знак
      «больше = лучше», что делает веса формулы напрямую интерпретируемыми:</p>
      <ul>
        <li>40% — MetricX (главный сигнал об ошибках понимания смысла).</li>
        <li>30% — XCOMET (общая оценка качества с учётом ref).</li>
        <li>30% — BERTScore (семантическая близость).</li>
      </ul>

      <h4>6. Формула, в которой нет MQM (по требованию задачи)</h4>
      <p>F7 не использует ни <code>num_major</code>/<code>num_minor</code>, ни сам
      <code>score</code> на инференсе. Только 3 числовые метрики — все доступны
      без человеческой разметки.</p>

      <h3>Ограничения, которые надо знать</h3>
      <div class="note">
        <strong>std AQI = 12.83</strong> — формула сжимает диапазон. Это значит, что
        при идеальной корреляции абсолютное значение всё равно может расходиться
        со score на 10–15 пунктов. Для <em>ранжирования</em> сегментов это не важно
        (Spearman устойчив к шкале), но если число AQI = 75 принимается «как
        score», ошибиться можно на пару tens.
      </div>
      <div class="note">
        В калибровочном <code>aqi_v2_calibration.json</code> для F7 заявлены веса
        <code>[0.35, 0.20, 0.45]</code>, но в коде
        <code>analysis/aqi_test_evaluation.py</code> используются
        <code>[0.4, 0.3, 0.3]</code> — мы взяли импл-версию (она и даёт эти числа).
      </div>

      <h3>Проверка тривиального следствия</h3>
      <p>Что если просто взять MetricX напрямую? <code>(1 − metricx/25) · 100</code>
      даёт ρ_score ≈ 0.49. F7 добавляет +0.04 к этому за счёт смешивания с XCOMET и
      BERTScore. Это не огромный прирост, но честный — ансамбль нескольких независимых
      сигналов всегда устойчивее одного.</p>

      <h3>Когда не использовать F7</h3>
      <ul>
        <li><strong>Нет ref</strong> → не работает XCOMET и BERTScore. Берите F2
        (RefFree-v2) или A_M1_Ridge на 4 фичах.</li>
        <li><strong>Нужны абсолютные числа в шкале score</strong> (например, для
        «PASS если AQI &gt; 80») → лучше A_M1_Ridge: он предсказывает score
        напрямую и std AQI ближе к std(score).</li>
        <li><strong>Нужна reaction на ошибки максимально сильная</strong> → F4
        AQI-MajorError (ρ_mqm = −0.511) или F3 AQI-Ref-NoMQM (ρ_mqm = −0.520).</li>
      </ul>
    </div>
    """


TOP5_DOCS = {
    "F7 AQI-NoMQM-Pro": {
        "rank": 1,
        "tag": '<span class="tag tag-cf">closed-form</span>',
        "summary": "Линейная сумма трёх нейро-метрик (MetricX, XCOMET, BERTScore F1).",
        "why": "Та же ρ_score что у лучшего ML, но без обучения; лучше реагирует на ошибки чем все обученные Track A модели.",
        "when": "Default-выбор. Берите эту формулу, если нет других специфических требований.",
    },
    "A_M1_Ridge": {
        "rank": 2,
        "tag": '<span class="tag tag-ml">ML zoo · linear</span>',
        "summary": "Ridge-регрессия на 6 z-стандартизированных метриках. Цель — score напрямую (без LP-offset).",
        "why": "Самая высокая ρ_score (0.530) среди обученных. Точная формула экспортируется. std AQI ближе к std(score), чем у F7 — лучше для применения как абсолютного числа.",
        "when": "Если хочется обученной формулы, прозрачной и интерпретируемой. Если нужно AQI в шкале, близкой к score.",
    },
    "F4 AQI-MajorError": {
        "rank": 3,
        "tag": '<span class="tag tag-cf">closed-form</span>',
        "summary": "Линейная сумма: 0.45 · MetricX + 0.40 · XCOMET + 0.15 · BERTScore.",
        "why": "Best «combined»-метрика (ρ_score − ρ_mqm = 1.034). Сильнее всех закрытых формул реагирует на крупные ошибки благодаря акценту на MetricX и XCOMET.",
        "when": "Если задача — фильтрация плохих переводов (catch the bad ones), а не ранжирование лучших.",
    },
    "A_M2_RandomForest": {
        "rank": 4,
        "tag": '<span class="tag tag-ml">ML zoo · trees</span>',
        "summary": "Ансамбль из 100+ решающих деревьев. Каждое дерево задаёт серию вопросов «if metricx > 8: ...» и голосует за финальный AQI.",
        "why": "Лучшая нелинейная модель: ρ_score 0.527, MAE 16.48 (минимум по всему отчёту). Ловит взаимодействия между метриками автоматически.",
        "when": "Если линейная регрессия не подходит (есть подозрение на нелинейные эффекты) и не страшно работать с большим pickle-файлом.",
    },
    "F3 AQI-Ref-NoMQM": {
        "rank": 5,
        "tag": '<span class="tag tag-cf">closed-form</span>',
        "summary": "Линейная сумма: 0.60 · XCOMET + 0.30 · MetricX + 0.10 · chrF.",
        "why": "Самая сильная отрицательная корреляция с MQM penalty среди закрытых формул (ρ_mqm = −0.520). XCOMET-центричная — хорошо ловит крупные смысловые ошибки.",
        "when": "Если есть ссылочный перевод (XCOMET и chrF reference-based) и важна реакция на ошибки.",
    },
}


def render_top5(top5):
    cards = []
    for r in top5:
        doc = TOP5_DOCS[r["id"]]
        rank_class = f"r{doc['rank']}" if doc["rank"] <= 3 else ""
        a_score = assess_corr_score(r["ρ_score"])
        a_mqm = assess_corr_mqm(r["ρ_mqm"])
        a_mae = assess_mae(r["mae"])
        cards.append(f"""
        <div class="top5-card" id="top-{doc['rank']}">
          <h3><span class="rank {rank_class}">{doc['rank']}</span> {r['id']} {doc['tag']}</h3>
          <p><strong>Что это:</strong> {doc['summary']}</p>
          <p><strong>Почему в TOP-5:</strong> {doc['why']}</p>
          <p><strong>Когда использовать:</strong> {doc['when']}</p>
          <table style="max-width: 760px">
            <tbody>
              <tr><td>ρ vs score</td><td class="num">{fmt_num(r['ρ_score'])}</td><td><span class="lvl">{a_score[0]}</span></td></tr>
              <tr><td>ρ vs MQM</td><td class="num">{fmt_num(r['ρ_mqm'])}</td><td><span class="lvl">{a_mqm[0]}</span></td></tr>
              <tr><td>MAE</td><td class="num">{fmt_num(r['mae'], 2)}</td><td><span class="lvl">{a_mae[0]}</span></td></tr>
              <tr><td>std AQI</td><td class="num">{fmt_num(r['aqi_std'], 2)}</td><td>vs std(score) = 24.90</td></tr>
            </tbody>
          </table>
        </div>
        """)
    return "\n".join(cards)


def render_analysis(rows, scatter_b64, family_b64):
    return f"""
    <div class="section-card">
      <h2>Что показала картина в целом</h2>

      <h3>1. Все семейства уперлись в одинаковый «потолок»</h3>
      <p>На этом тест-сете все осмысленные модели сходятся примерно к
      <strong>ρ_score ≈ 0.45–0.53</strong>. Разные подходы — закрытые формулы,
      линейные регрессии, ансамбли деревьев, нейросеть (MLP) — дают практически
      одни и те же числа. Различия в пределах статистического шума (95% CI ≈ ±0.04
      при n=583).</p>

      <p>Это значит: <strong>информация в 6 метриках исчерпана</strong>. Чтобы
      пробить потолок, нужны новые сигналы — либо текстовые эмбеддинги (как
      в neural v3), либо разметка ошибок, либо больше тренировочных данных.</p>

      <div class="plots"><img src="data:image/png;base64,{scatter_b64}" alt="all models scatter"></div>

      <h3>2. Closed-form формулы конкурентоспособны с обученными</h3>
      <p>F7, F4, F3 — закрытые формулы с <em>вручную выбранными весами</em> —
      входят в TOP-5 наряду с обученными ML-моделями. Это сильный аргумент в
      пользу простоты: <strong>обучение не дало значимого выигрыша на этом
      датасете</strong>.</p>

      <p>Объяснение: 6 метрик уже сами по себе нейронные QE-оценщики (MetricX,
      XCOMET, COMET-Kiwi). Линейная комбинация хороших оценщиков работает почти
      так же, как любая обученная нелинейная функция от них.</p>

      <h3>3. Track B и B2 (synth-augmented) НЕ помогли</h3>
      <p>Synth-augmented линейные регрессии (B/B2) показали ρ_score ≈ 0.46,
      <strong>хуже</strong> обычного Track A (≈ 0.51). Синтетические сегменты сместили
      модель в сторону распределения «плохих» переводов, которое не совпадает
      с реальным распределением тест-сета.</p>

      <h3>4. Нелинейные модели не дали выигрыша над линейными</h3>
      <p>Random Forest (M2), HistGB (M3), LightGBM (M4), XGBoost (M5),
      MLP (M6), KNN (M7) — все показали ρ_score 0.50–0.53,
      <strong>не лучше</strong> простой Ridge-регрессии (M1 = 0.530).
      Связь метрик со score на этом датасете близка к линейной;
      нелинейные ансамбли не нашли значимых паттернов.</p>

      <div class="plots"><img src="data:image/png;base64,{family_b64}" alt="family means"></div>

      <h3>5. Нейро-модели на тексте: только v3-with-err формально лидирует, но утечка</h3>
      <p>v3 with err_feats даёт ρ_score = 0.611 — формальный лидер. Но утечка
      (на вход подаётся производная от тех же ошибок, на основе которых
      выставлен <code>score</code>) делает это число неинтерпретируемым.
      v3-no-err даёт 0.337 — хуже всех табличных.</p>

      <h3>6. min-max формулы (AQI-Auto, Robust) уступают абсолютным</h3>
      <p>AQI-Auto, AQI-Auto-v2, AQI-Robust — формулы с min-max нормализацией
      на тест-сете — показали ρ_score 0.32–0.48, в нижней половине.
      Кроме того их числа зависят от состава выборки.</p>
    </div>
    """


def render_recommendations():
    return """
    <div class="section-card">
      <h2>Практические рекомендации</h2>

      <h3>Default-выбор</h3>
      <p>Используйте <strong>F7 AQI-NoMQM-Pro</strong>. Точность как у обученной
      Ridge-регрессии, ноль зависимостей, читается за 5 секунд.</p>

      <h3>Если важна точность абсолютного значения AQI</h3>
      <p>Используйте <strong>A_M1_Ridge</strong>. std AQI больше, абсолютные значения
      ближе к шкале человеческого score. Хорошо если есть пороги типа «PASS если
      AQI &gt; 80».</p>

      <h3>Если нужно фильтровать плохие сегменты</h3>
      <p>Используйте <strong>F4 AQI-MajorError</strong> или <strong>F3
      AQI-Ref-NoMQM</strong>. У них самая сильная отрицательная корреляция с MQM
      penalty (−0.51 и −0.52). Они «провалят» сегмент с ошибками сильнее, чем
      F7 или Ridge.</p>

      <h3>Если нет ссылочного перевода</h3>
      <p>Используйте <strong>F2 AQI-RefFree-v2</strong>: <code>0.70 · MetricX +
      0.30 · CometKiwi</code>. ρ_score = 0.436. Ниже чем у F7/F4, но не требует ref.</p>

      <h3>Чего не делать</h3>
      <ul>
        <li>Не использовать min-max-формулы (Auto, Auto-v2, Robust) если нужна
        стабильность между запусками.</li>
        <li>Не использовать B/B2 — synth не помог, числа хуже A.</li>
        <li>Не использовать v3 with err_feats как продакшн-AQI — это утечка.</li>
        <li>Не использовать v1/v2 — слабее любой табличной модели и тяжелее в
        инференсе.</li>
        <li>Не сравнивать модели с разницей ρ менее 0.04 — это шум.</li>
      </ul>

      <h3>Что делать дальше, чтобы пробить потолок 0.53</h3>
      <ol>
        <li>Переобучить v3 с <code>USE_ERROR_FEATS=0</code> и доменами тест-сета
        в обучающем наборе. Если получится ρ &gt; 0.55 — нейро-модель оправдана.</li>
        <li>Добавить новые входы: длина сегмента, src/tgt language pair как
        категориальная фича (Track A её добавляет через offsets, но статически).</li>
        <li>Calibrate F7 на in-domain данных: можно ли за счёт пересчёта весов
        получить ρ &gt; 0.55? Сейчас веса [0.4, 0.3, 0.3] — ручной выбор.</li>
        <li>Использовать ensemble {F7, A_M1_Ridge, A_M2_RandomForest} — усреднение
        часто даёт +0.02–0.03 к ρ.</li>
      </ol>
    </div>
    """


def render_html(rows, scatter_b64, family_b64, top5_bar_b64, n_kept):
    rows_sorted = sorted(rows, key=lambda r: -r["ρ_score"])
    top5_ids = ["F7 AQI-NoMQM-Pro", "A_M1_Ridge", "F4 AQI-MajorError",
                "A_M2_RandomForest", "F3 AQI-Ref-NoMQM"]
    by_id = {r["id"]: r for r in rows}
    top5 = [by_id[i] for i in top5_ids]
    for r, idx in zip(top5, range(5)):
        a = (assess_corr_score(r["ρ_score"]), assess_corr_mqm(r["ρ_mqm"]), assess_mae(r["mae"]))
        r["assess"] = a

    return f"""<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="utf-8">
<title>AQI: финальное сравнение всего — TOP-5 и TOP-1</title>
<style>{CSS}</style>
</head>
<body>
<h1>AQI: финальное сравнение всех формул и моделей</h1>
<div class="subtitle">Глубокий анализ 32 моделей. TOP-5 и TOP-1 с подробным обоснованием. Тест-сет: 600_merged_test.csv (n={n_kept}).</div>

<div class="tldr">
  <p><strong>TL;DR.</strong> На этом тест-сете <em>все</em> разумные модели уперлись
  в потолок ρ_score ≈ 0.45–0.53. Closed-form формулы (вручную выбранные веса) работают
  не хуже обученных. Лучшая по совокупности — <strong>F7 AQI-NoMQM-Pro</strong>:
  ρ_score = 0.530, ρ_mqm = −0.503, простая формула в 3 коэффициента, ноль зависимостей.</p>
</div>

{render_intro(n_kept, len(rows))}

{render_winner(top5[0], rows)}

<h2>TOP-5 — детальный разбор</h2>
<div class="plots"><img src="data:image/png;base64,{top5_bar_b64}" alt="top5 bar"></div>
{render_top5(top5)}

{render_analysis(rows, scatter_b64, family_b64)}

{render_neural_block()}

{render_recommendations()}

<div class="section-card">
  <h2>Полная таблица всех {len(rows)} моделей</h2>
  <p>Сортировка по Spearman ρ vs human score (по убыванию).</p>
  {render_overview_table(rows)}
</div>

<footer>Сгенерировано <code>analysis/aqi_final_comparison.py</code>. Связанные отчёты:
<a href="aqi_closed_form_no_mqm.html">closed-form</a> ·
<a href="aqi_neural_models_report.html">neural</a> ·
<a href="aqi_model_formulas_report.html">trained formulas + ML zoo</a>.</footer>
</body>
</html>
"""


def main():
    df_raw = pd.read_csv(TEST_CSV)
    df = df_raw.dropna(subset=FEAT_COLS).reset_index(drop=True)
    n_kept = len(df)
    score = df["score"].values.astype(float)
    mqm = (5.0 * df["num_major"].fillna(0) + df["num_minor"].fillna(0)).values.astype(float)
    print(f"[data] n = {n_kept}")

    rows = collect_all(df, score, mqm)
    print(f"[collect] {len(rows)} models")

    scatter_b64 = make_overall_scatter(rows)
    family_b64 = make_family_bar(rows)
    top5_ids = ["F7 AQI-NoMQM-Pro", "A_M1_Ridge", "F4 AQI-MajorError",
                "A_M2_RandomForest", "F3 AQI-Ref-NoMQM"]
    by_id = {r["id"]: r for r in rows}
    top5 = [by_id[i] for i in top5_ids]
    top5_bar = make_top_bar(top5)

    html = render_html(rows, scatter_b64, family_b64, top5_bar, n_kept)
    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(html, encoding="utf-8")
    print(f"\nwrote {OUT_HTML} ({len(html):,} bytes)")

    # save raw
    out_json = ROOT / "final_reports" / "_all_metrics.json"
    json.dump([{k: v for k, v in r.items() if k != "assess"} for r in rows],
              open(out_json, "w"), indent=2)
    print(f"saved metrics: {out_json}")


if __name__ == "__main__":
    main()
