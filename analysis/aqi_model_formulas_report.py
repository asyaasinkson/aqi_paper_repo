"""
HTML report: model-derived AQI formulas (linear regressions + sklearn ML zoo)
evaluated on 600_merged_test.csv.

Two big sections:
  PART A — modelы предсказывающие human `score` (Track A/B2/B linear, ML zoo task A)
  PART B — модели предсказывающие MQM / наличие ошибок / severity класс
           (Track B1 linear, ML zoo B1/B2_has_major/B3_severity)

PART B оценивается прежде всего против `mqm_penalty`, не против `score`.
MQM penalty считается более объективной метрикой качества — она основана
на конкретных размеченных ошибках, а не на интуитивной оценке аннотатора.

Audience: not a programmer. Explanations are deliberately simple, with
analogies and minimal jargon.
"""

from __future__ import annotations

import base64
import io
import json
import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
TEST_CSV = ROOT / "data" / "600_merged_test.csv"
OUT_HTML = ROOT / "final_reports" / "aqi_model_formulas_report.html"

FORMULAS_DIR = ROOT / "aqi_artifacts" / "formulas"
MODELS_DIR = ROOT / "aqi_artifacts" / "models"

FEAT_COLS = ["bert_xxl_f1", "chrf", "cometkiwi_xxl",
             "metricx_hybrid_xxl", "ter", "xcomet"]

# Naive baselines (computed once)
NAIVE_MAE = 20.29
NAIVE_RMSE = 24.88
SCORE_STD = 24.90


# ---------- transforms (Track B) ----------

def apply_transforms(df):
    """Track B feature transforms — flip every metric into quality direction
    in [0, 1]. Mirrors analysis/aqi_formula_trainer.py:apply_transforms."""
    out = df.copy()
    b = 0.85
    out["bert_xxl_f1"] = ((out["bert_xxl_f1"].clip(b, 1.0) - b) / (1.0 - b))
    for col in ("xcomet", "cometkiwi_xxl"):
        s = out[col]
        if s.dropna().max() > 1.5:
            s = s / 100.0
        out[col] = s.clip(0.0, 1.0)
    mx = out["metricx_hybrid_xxl"].clip(0.0, 25.0)
    out["metricx_hybrid_xxl"] = (25.0 - mx) / 25.0
    cf = out["chrf"]
    if cf.dropna().max() > 1.5:
        cf = cf / 100.0
    out["chrf"] = cf.clip(0.0, 1.0)
    ter = out["ter"]
    if ter.dropna().max() > 1.5:
        ter = ter / 100.0
    out["ter"] = (1.0 - ter).clip(0.0, 1.0)
    return out


# ---------- linear formula loader / predictor ----------

def lp_key(row):
    return f"{row['src_lang']}->{row['tgt_lang']}"


def predict_linear(jspec, df, transforms):
    feats = jspec["features"]
    mu = np.array(jspec["scaler_mean"], dtype=float)
    sd = np.array(jspec["scaler_scale"], dtype=float)
    coefs = np.array([jspec["coefficients"][f] for f in feats], dtype=float)
    intercept = float(jspec["intercept_boot_median"])
    lp_offsets = jspec.get("lp_offsets", {})

    work = df[feats].copy()
    if transforms:
        # need full df to detect 0-100 scales
        work_full = df[FEAT_COLS].copy()
        work_full = apply_transforms(work_full)
        work = work_full[feats]

    z = (work.values - mu) / sd
    lp = df.apply(lp_key, axis=1).values
    offs = np.array([lp_offsets.get(p, 0.0) for p in lp])
    pred = z @ coefs + intercept + offs
    return np.clip(pred, 0, 100)


# ---------- sklearn pkl predictor ----------

def predict_pkl(payload, df):
    feats = payload["feature_names"]
    X = df[feats].values
    pred = payload["model"].predict(X)
    return np.clip(pred, 0, 100)


def predict_pkl_raw(payload, df):
    """Predict без clip — для B1 (mqm penalty regressor)."""
    feats = payload["feature_names"]
    X = df[feats].values
    return payload["model"].predict(X)


def predict_proba_pkl(payload, df):
    """For binary classifier — return P(class=1) (= P(has_major))."""
    feats = payload["feature_names"]
    X = df[feats].values
    return payload["model"].predict_proba(X)[:, 1]


def predict_expected_class(payload, df):
    """For multi-class — return expected class index (sum k * P(class=k))."""
    feats = payload["feature_names"]
    X = df[feats].values
    proba = payload["model"].predict_proba(X)
    classes = payload["model"].classes_
    # classes are encoded ints 0..K-1
    expected = (proba * np.arange(proba.shape[1])).sum(axis=1)
    return expected


# ---------- evaluation ----------

def evaluate(aqi, score, mqm):
    aqi = np.asarray(aqi, dtype=float)
    score = np.asarray(score, dtype=float)
    mqm = np.asarray(mqm, dtype=float)
    return {
        "pearson_score": float(stats.pearsonr(aqi, score)[0]),
        "spearman_score": float(stats.spearmanr(aqi, score)[0]),
        "pearson_mqm": float(stats.pearsonr(aqi, mqm)[0]),
        "spearman_mqm": float(stats.spearmanr(aqi, mqm)[0]),
        "mae_score": float(np.mean(np.abs(aqi - score))),
        "rmse_score": float(np.sqrt(np.mean((aqi - score) ** 2))),
        "aqi_mean": float(np.mean(aqi)),
        "aqi_std": float(np.std(aqi)),
        "aqi_min": float(np.min(aqi)),
        "aqi_max": float(np.max(aqi)),
    }


# ---------- assessments (same as other reports) ----------

def assess_corr_score(r):
    if r is None or not np.isfinite(r):
        return ("—", "")
    a = abs(r)
    if r < 0:
        return ("неверный знак", "Корреляция отрицательная — модель работает наоборот.")
    if a < 0.1:
        return ("на уровне случая", "Сигнала почти нет.")
    if a < 0.3:
        return ("слабая", "Шум большой, лучше случайного.")
    if a < 0.5:
        return ("средняя", "Уровень простых QE-метрик.")
    if a < 0.7:
        return ("хорошая", "Уровень нейро-QE.")
    if a < 0.85:
        return ("высокая", "Близко к state-of-the-art.")
    return ("очень высокая", "Подозрительно высоко на segment-level — проверить на утечку.")

def assess_corr_mqm(r):
    if r is None or not np.isfinite(r):
        return ("—", "")
    if r > 0:
        return ("неверный знак", "AQI растёт с числом ошибок — сломано.")
    a = abs(r)
    if a < 0.1:
        return ("на уровне случая", "AQI почти не реагирует на ошибки.")
    if a < 0.3:
        return ("слабая", "Слабый сигнал об ошибках.")
    if a < 0.5:
        return ("средняя", "Заметно реагирует на ошибки.")
    if a < 0.7:
        return ("хорошая", "Сильный сигнал.")
    if a < 0.85:
        return ("высокая", "Очень сильный — на segment-level подозрительно.")
    return ("очень высокая", "Почти всегда утечка меток.")

def assess_mae(mae):
    if mae is None or not np.isfinite(mae):
        return ("—", "")
    if mae > NAIVE_MAE - 0.5:
        return ("≥ naive", f"MAE ≥ {NAIVE_MAE:.1f} (предсказание медианы). Модель не лучше тривиальной стратегии.")
    if mae > NAIVE_MAE * 0.85:
        return ("чуть лучше naive", f"Незначительно лучше naive ({NAIVE_MAE:.1f}).")
    if mae > 14:
        return ("средне", f"Лучше naive, но точность ограниченная.")
    if mae > 10:
        return ("хорошо", "Заметно лучше naive.")
    return ("очень хорошо", "Близко к шуму аннотаторов.")

def assess_rmse(rmse):
    if rmse is None or not np.isfinite(rmse):
        return ("—", "")
    if rmse > NAIVE_RMSE - 0.5:
        return ("≥ naive", f"RMSE ≥ {NAIVE_RMSE:.1f}. Не лучше mean-предиктора.")
    if rmse > NAIVE_RMSE * 0.85:
        return ("чуть лучше naive", f"Незначительно лучше naive ({NAIVE_RMSE:.1f}).")
    if rmse > 18:
        return ("средне", "Лучше naive, точность средняя.")
    if rmse > 13:
        return ("хорошо", "Заметно лучше naive.")
    return ("очень хорошо", "Близко к шуму.")

def assess_std(std):
    if std is None or not np.isfinite(std):
        return ("—", "")
    ratio = std / SCORE_STD
    if ratio < 0.3:
        return ("сильно сжато", f"std AQI = {ratio:.2f} × std(score). Шкала зажата.")
    if ratio < 0.5:
        return ("сжато", f"std AQI = {ratio:.2f} × std(score). Заметная компрессия.")
    if ratio < 0.8:
        return ("умеренно сжато", f"std AQI = {ratio:.2f} × std(score). Лёгкая компрессия (типично для регрессии).")
    if ratio < 1.3:
        return ("совпадает", f"std AQI ≈ std(score) ({ratio:.2f}×).")
    return ("раздуто", f"std AQI = {ratio:.2f} × std(score).")


# ---------- plots ----------

def fig_to_b64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def make_plots(name, aqi, score, mqm):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    aqi = np.asarray(aqi); score = np.asarray(score); mqm = np.asarray(mqm)

    ax = axes[0]
    ax.scatter(score, aqi, s=10, alpha=0.45, color="#2b6cb0", edgecolors="none")
    lo, hi = float(min(score.min(), aqi.min())), float(max(score.max(), aqi.max()))
    ax.plot([lo, hi], [lo, hi], "r--", lw=0.8)
    ax.set_xlabel("human score"); ax.set_ylabel("predicted AQI")
    ax.set_title(f"{name}  predicted vs human score")
    ax.grid(True, alpha=0.25)

    ax = axes[1]
    ax.scatter(mqm, aqi, s=10, alpha=0.45, color="#c53030", edgecolors="none")
    ax.set_xlabel("MQM penalty"); ax.set_ylabel("predicted AQI")
    ax.set_title(f"{name}  predicted vs MQM penalty")
    ax.grid(True, alpha=0.25)

    ax = axes[2]
    ax.hist(aqi, bins=40, color="#4a5568", alpha=0.85)
    ax.set_xlabel("predicted AQI"); ax.set_ylabel("count")
    ax.set_title(f"{name}  distribution")
    ax.grid(True, alpha=0.25)

    fig.tight_layout()
    return fig_to_b64(fig)


def make_plots_for_mqm(name, pred, score, mqm):
    """Plots для MQM-моделей: главный scatter pred×MQM, вторичный pred×score, hist."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    pred = np.asarray(pred); score = np.asarray(score); mqm = np.asarray(mqm)

    ax = axes[0]
    ax.scatter(mqm, pred, s=10, alpha=0.45, color="#c53030", edgecolors="none")
    ax.set_xlabel("MQM penalty (true)"); ax.set_ylabel("predicted")
    ax.set_title(f"{name}  predicted vs MQM penalty")
    ax.grid(True, alpha=0.25)

    ax = axes[1]
    ax.scatter(score, pred, s=10, alpha=0.45, color="#2b6cb0", edgecolors="none")
    ax.set_xlabel("human score"); ax.set_ylabel("predicted")
    ax.set_title(f"{name}  predicted vs score (должна быть отрицательная связь)")
    ax.grid(True, alpha=0.25)

    ax = axes[2]
    ax.hist(pred, bins=40, color="#4a5568", alpha=0.85)
    ax.set_xlabel("predicted value"); ax.set_ylabel("count")
    ax.set_title(f"{name}  distribution")
    ax.grid(True, alpha=0.25)

    fig.tight_layout()
    return fig_to_b64(fig)


def make_comparison_bar(rows):
    names = [r["id"] for r in rows]
    s_score = [r["metrics"]["spearman_score"] for r in rows]
    s_mqm = [r["metrics"]["spearman_mqm"] for r in rows]
    fig, ax = plt.subplots(figsize=(15, 5))
    x = np.arange(len(names)); w = 0.4
    ax.bar(x - w / 2, s_score, w, label="Spearman ρ vs human score", color="#2b6cb0")
    ax.bar(x + w / 2, [-v for v in s_mqm], w, label="−Spearman ρ vs MQM penalty", color="#c53030")
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=35, ha="right", fontsize=10)
    ax.axhline(0, color="#000", lw=0.5)
    ax.set_ylabel("Spearman ρ")
    ax.set_title("Comparison — Spearman ρ across all model-based formulas")
    ax.legend(); ax.grid(True, alpha=0.25, axis="y")
    fig.tight_layout()
    return fig_to_b64(fig)


# ---------- model docs (very plain language) ----------

# Group introductions — how each family of models works, in plain language.

GROUP_DOCS = {
    "track_a": {
        "title": "Track A — линейные регрессии (ridge / lasso / elasticnet)",
        "intro": """
<p><strong>Что это.</strong> Линейная регрессия — самый простой
обучаемый «прогнозатор». Идея: каждой из 6 метрик присваивается свой
<em>вес</em> (положительный или отрицательный), и AQI получается как сумма
<code>вес₁·метрика₁ + вес₂·метрика₂ + … + смещение</code>. Веса
автоматически подбираются на тренировочных данных, чтобы предсказание
было как можно ближе к человеческому <code>score</code>.</p>

<p><strong>Аналогия.</strong> Представьте оценщика, который знает 6
показателей машины и должен назвать цену. Он берёт каждый показатель
с каким-то коэффициентом («двигатель × 1.5», «пробег × −0.8», ...),
складывает и выдаёт ответ. Тренировка — это поиск этих коэффициентов
по тысячам прошлых сделок.</p>

<p><strong>Чем отличаются ridge / lasso / elasticnet.</strong> Все трое
строят такую же сумму «вес × метрика», но добавляют разные «штрафы»
к слишком большим весам, чтобы модель не запоминала шум:</p>
<ul>
  <li><strong>Ridge</strong> — штрафует квадрат каждого веса. Все 6
  метрик в итоге используются, но веса сбалансированы и не уходят в
  крайности.</li>
  <li><strong>Lasso</strong> — штрафует абсолютную величину веса.
  Может вообще обнулить какие-то метрики (модель сама решает: «эта
  метрика лишняя»). Получается более простая формула.</li>
  <li><strong>Elasticnet</strong> — комбинация обоих штрафов. Компромисс:
  чуть-чуть прореживает признаки, чуть-чуть сглаживает остальные.</li>
</ul>

<p><strong>LP offset.</strong> Track A учитывает, что разные пары
языков сложнее или легче (en→ru ≠ cs→de). На каждую пару языков есть
заранее посчитанная «поправка»: cs→de_DE: +12.08, en→cs_CZ: +10.78,
en→et_EE: −3.94, en→ru_RU: +4.57. Сначала модель предсказывает
<em>остаток</em> (score без поправки), потом поправка добавляется
обратно. Это помогает модели не «учить» разницу языков весами —
она их получает бесплатно как смещение.</p>

<p><strong>4-feat варианты</strong> отбрасывают <code>bert_xxl_f1</code> и
<code>chrf</code>, оставляя только 4 «сильных» метрики
(<code>cometkiwi_xxl</code>, <code>metricx_hybrid_xxl</code>, <code>ter</code>,
<code>xcomet</code>). Идея: эти 4 — самые информативные, остальные две
больше путают модель, чем помогают.</p>

<p><strong>Стандартизация (z-score).</strong> Перед тем как умножать
на веса, каждая метрика приводится к одной шкале:
<code>z(x) = (x − среднее) / разброс</code>. Это значит, что метрика,
у которой типичное значение около 0.8 (BERT-F1) и метрика около 56 (chrF)
становятся сопоставимыми — обе колеблются примерно в одинаковых
диапазонах. Без этого вес для chrF был бы автоматически в 70 раз
меньше веса для BERT-F1.</p>
"""
    },
    "track_b2": {
        "title": "Track B2 — линейные на synth-augmented данных",
        "intro": """
<p><strong>Что это.</strong> Та же линейная регрессия, что в Track A,
но обученная на расширенном датасете: 3,450 настоящих сегментов +
2,682 синтетически испорченных (целевой score им проставляли отдельно).
Идея — дать модели больше точек, особенно с низким качеством, чтобы
она лучше различала плохие переводы.</p>

<p><strong>Зачем синтетика.</strong> В реальных данных большая часть
сегментов получает score 80–100 (хорошие переводы). Откровенно плохих
мало, и модель из них плохо учится тому, как отличать «среднее» от
«отвратительного». Синтетические перестановки (порча слов, пропуски,
неверные термины) дают модели контролируемые «плохие» примеры.</p>

<p><strong>Что в формуле другое.</strong> Веса будут отличаться
от Track A — модель «увидела» другую смесь данных. На реальном
тест-сете synth-augmented модели могут работать лучше или хуже —
проверим по числам.</p>
"""
    },
    "track_b": {
        "title": "Track B — линейные с трансформациями + synth",
        "intro": """
<p><strong>Что это.</strong> Track B = Track B2 + предварительная
обработка («трансформация») каждой метрики. Перед обучением все
6 метрик переводятся в общую шкалу [0, 1], где «0» = плохо,
«1» = идеально. Это та же идея что в закрытых F-формулах:</p>

<ul>
  <li><code>metricx_hybrid_xxl</code>: переворот «ошибка → качество»:
  <code>(25 − metricx)/25</code>.</li>
  <li><code>ter</code>: тоже переворот: <code>1 − ter/100</code>.</li>
  <li><code>bert_xxl_f1</code>: BERT-F1 типично около 0.85+ для любых
  переводов (даже плохих), поэтому шкалу растягивают: только диапазон
  [0.85, 1.0] идёт в [0, 1], всё ниже становится 0.</li>
  <li><code>chrf</code>, <code>xcomet</code>, <code>cometkiwi_xxl</code>: масштабируем в [0, 1]
  если они в [0, 100].</li>
</ul>

<p><strong>Зачем.</strong> Линейная регрессия ожидает, что «больше = лучше»
для каждой фичи (или прямо наоборот). Когда метрики уже все в
quality-направлении и в [0, 1], веса легче интерпретировать и обучение
устойчивее.</p>
"""
    },
    "track_b1_as_score": {
        "title": "Track B1 (linear) — формулы со MQM-трансформацией target, выводят score",
        "intro": """
<p><strong>Что это.</strong> Линейные регрессии (ridge / lasso / elasticnet), где на
этапе обучения цель <code>score</code> прошла квантильную трансформацию через MQM penalty
(чтобы веса лучше ловили сигнал об ошибках). На инференсе формула возвращает значение
~70 + residual + LP_offset — фактически предсказанный <strong>score</strong>, не штраф.</p>
<p>Поэтому здесь они в PART A. Реальные MQM-предикторы — <strong>в PART B</strong> ниже
(<code>B1_M1_Ridge</code> и далее, файлы <code>B1_mqm_penalty_reg_*.pkl</code>).</p>
"""
    },
    "track_b1": {
        "title": "Track B1 — линейные регрессии, цель = MQM penalty",
        "intro": """
<p><strong>Что это.</strong> Те же линейные регрессии (ridge / lasso / elasticnet),
но с другой целью: предсказывать не <code>score</code>, а <code>mqm_penalty</code> —
сумму штрафов за ошибки в сегменте (5 за major + 1 за minor).</p>

<p><strong>Почему MQM может быть полезнее score.</strong> Score — субъективная оценка
аннотатора по шкале 0–100, в неё вмешиваются впечатление, усталость, личные
предпочтения. <strong>MQM penalty объективнее</strong>: аннотатор размечает
конкретные ошибки в тексте, а штраф считается по жёсткой формуле.
Если хочется числа, которое отражает «насколько в переводе много реальных
ошибок» — это MQM.</p>

<p><strong>Как читать корреляции для этих моделей.</strong> У них переворачивается
основная метрика: главное теперь — <strong>ρ vs MQM penalty</strong>, и она должна
быть <strong>положительной</strong> (модель предсказывает MQM напрямую). Корреляция со
<code>score</code> у них <strong>отрицательная</strong>: чем больше предсказанный
штраф — тем ниже качество, тем ниже score.</p>

<p><strong>Track B1 применяет квантильные трансформации</strong> к MQM penalty (она
сильно скошена — много нулей). Это помогает регрессии найти более линейные веса.</p>
"""
    },
    "ml_b1": {
        "title": "ML zoo Task B1 — предсказание MQM penalty",
        "intro": """
<p>Те же 7 алгоритмов (Ridge, RandomForest, HistGB, LightGBM, XGBoost, MLP, KNN),
но с целью <code>mqm_penalty</code>. Каждая модель учится предсказывать сумму
штрафов за ошибки.</p>
<p>Главная метрика — <strong>ρ vs MQM penalty</strong> (положительная, выше = лучше).</p>
"""
    },
    "ml_b2": {
        "title": "ML zoo Task B2 — наличие крупных ошибок (binary classification)",
        "intro": """
<p>Бинарная классификация: <em>есть ли в сегменте хоть одна major-ошибка?</em>
Модель возвращает <strong>вероятность</strong> P(has_major) ∈ [0, 1].</p>
<p>Как использовать в качестве AQI: <code>AQI = (1 − P(has_major)) · 100</code> —
если вероятность major-ошибки маленькая, AQI высокий.</p>
<p>Главная метрика — корреляция P(has_major) с MQM penalty (должна быть
<strong>положительной</strong>: больше вероятность ошибки ⇒ больше реального штрафа).
Со <code>score</code> — отрицательная.</p>
"""
    },
    "ml_b3": {
        "title": "ML zoo Task B3 — severity класс (3-class classification)",
        "intro": """
<p>Multi-class классификация: к какому классу относится сегмент —
<code>clean</code> (нет ошибок), <code>minor</code> (только мелкие),
<code>major</code> (есть крупные)?</p>
<p>Модель возвращает 3 вероятности. Мы превращаем их в число —
<strong>expected class index</strong> = <code>0·P(clean) + 1·P(major) + 2·P(minor)</code>
(в трен.данных классы кодируются 0/1/2). Это число тоже коррелирует с MQM penalty,
но шкала своя.</p>
<div class="note">
<strong>Surrogate caveat.</strong> 3-class классификатор сложнее интерпретировать:
expected_class_idx — это не AQI и не штраф. Используется только для измерения
ранговой согласованности с MQM. Practical AQI из B3 — это P(clean)·100.
</div>
"""
    },
    "ml_zoo": {
        "title": "ML zoo M1–M7 — большой набор алгоритмов",
        "intro": """
<p><strong>Что это.</strong> Семь разных алгоритмов машинного обучения,
все обученные на одной задаче: предсказать <code>score</code> по 6
метрикам. Все принимают одни и те же 6 чисел на вход, отличаются
<em>тем как</em> они выводят ответ. Веса/правила автоматически
подобраны на 3,450 тренировочных сегментах.</p>

<p><strong>Зачем разные модели.</strong> Линейная регрессия ловит
только линейные связи (если вырастет одна метрика — AQI поднимется
пропорционально). Но реальные связи могут быть нелинейными:
<em>«если xcomet больше 0.7, то metricx уже почти не важен; а если
xcomet меньше 0.3, то metricx становится решающим»</em>.
Tree-based и нейросетевые модели умеют ловить такие правила
самостоятельно. KNN — вообще не строит формулу, а ищет похожие
прецеденты в тренировочной базе.</p>
"""
    },
}


# Per-formula docs (linear) and per-model docs (ML zoo).
# id -> {title, kind, source, summary, plain_explainer, pros, cons, leak}

LINEAR_DOCS = {
    # Track A
    "A_ridge": {
        "title": "A_ridge (Track A · ridge · 6 features)",
        "group": "track_a",
        "summary": "Линейная регрессия со штрафом квадрата весов (ridge). Использует все 6 метрик. Цель — предсказать score минус LP-поправку.",
    },
    "A_lasso": {
        "title": "A_lasso (Track A · lasso · 6 features)",
        "group": "track_a",
        "summary": "Линейная регрессия с лассо-штрафом — модель может занулить какие-то метрики. Здесь bert_xxl_f1 получил очень маленький вес (0.087) — почти выбит.",
    },
    "A_elasticnet": {
        "title": "A_elasticnet (Track A · elasticnet · 6 features)",
        "group": "track_a",
        "summary": "Компромисс: лёгкое прореживание + сглаживание весов. Цель — найти баланс между ridge и lasso.",
    },
    "A_ridge_4feat": {
        "title": "A_ridge_4feat (Track A · ridge · 4 features)",
        "group": "track_a",
        "summary": "То же что A_ridge, но без bert_xxl_f1 и chrf. Идея — эти две метрики менее информативны, лучше на них не учиться.",
    },
    "A_lasso_4feat": {
        "title": "A_lasso_4feat (Track A · lasso · 4 features)",
        "group": "track_a",
        "summary": "Lasso на 4 «сильных» метриках. Веса больше по абсолютной величине — каждая фича несёт больше нагрузки.",
    },
    "A_elasticnet_4feat": {
        "title": "A_elasticnet_4feat (Track A · elasticnet · 4 features)",
        "group": "track_a",
        "summary": "Elasticnet на 4 фичах. Аналогично — ужатый набор входов.",
    },

    # Track B2
    "B2_ridge": {
        "title": "B2_ridge (Track B2 · ridge · synth-augmented)",
        "group": "track_b2",
        "summary": "Ridge на 3,450 настоящих + 2,682 синтетических сегментах. Использует те же 6 метрик в исходных шкалах, без трансформаций.",
    },
    "B2_lasso": {
        "title": "B2_lasso (Track B2 · lasso · synth-augmented)",
        "group": "track_b2",
        "summary": "Lasso на расширенном датасете. Может занулять веса; здесь все 6 фичей остались.",
    },
    "B2_elasticnet": {
        "title": "B2_elasticnet (Track B2 · elasticnet · synth-augmented)",
        "group": "track_b2",
        "summary": "Elasticnet на расширенном датасете.",
    },

    # Track B
    "B_ridge": {
        "title": "B_ridge (Track B · ridge · transforms + synth)",
        "group": "track_b",
        "summary": "Ridge на синтетике + предварительной трансформации фич в [0, 1] quality-направление. Веса на пре-обработанных фичах.",
    },
    "B_lasso": {
        "title": "B_lasso (Track B · lasso · transforms + synth)",
        "group": "track_b",
        "summary": "Lasso версия с трансформациями.",
    },
    "B_elasticnet": {
        "title": "B_elasticnet (Track B · elasticnet · transforms + synth)",
        "group": "track_b",
        "summary": "Elasticnet с трансформациями.",
    },

    # Track B1 — predict MQM penalty
    "B1_ridge": {
        "title": "B1_ridge (Track B1 · ridge · target = MQM penalty)",
        "group": "track_b1",
        "summary": "Ridge регрессия предсказывающая MQM penalty (5·major + 1·minor). С квантильными трансформациями фич.",
    },
    "B1_lasso": {
        "title": "B1_lasso (Track B1 · lasso · target = MQM penalty)",
        "group": "track_b1",
        "summary": "Lasso версия. Может занулять веса метрик, которые не помогают предсказывать MQM.",
    },
    "B1_elasticnet": {
        "title": "B1_elasticnet (Track B1 · elasticnet · target = MQM penalty)",
        "group": "track_b1",
        "summary": "Elasticnet версия.",
    },
}

ML_DOCS = {
    "M1_Ridge": {
        "title": "M1 · Ridge regression",
        "summary": "Линейная регрессия со штрафом весов. Самая простая модель в zoo — фактически экзотическая копия Track A, но без LP offset (предсказывает score напрямую).",
        "plain": (
            "<p>Ridge собирает простую сумму: <em>каждая метрика умножается "
            "на свой вес и складывается с другими</em>. Веса подобраны "
            "автоматически на тренировочных данных так, чтобы ответ был "
            "как можно ближе к настоящему score. Штраф «не делать веса "
            "слишком большими» (regularization) защищает от переобучения.</p>"
            "<p>Понятна по числам, легко экспортируется в формулу — отсюда "
            "она часто и используется как baseline.</p>"
        ),
        "pros": ["Самая прозрачная — есть точная формула.",
                 "Быстрая, не переобучается.",
                 "Числа интерпретируются: положительный вес = метрика повышает AQI."],
        "cons": ["Только линейные связи — пропускает нелинейные эффекты.",
                 "Все 6 фичей сразу — не делает отбор."],
    },
    "M2_RandomForest": {
        "title": "M2 · Random Forest",
        "summary": "Ансамбль из сотен решающих деревьев. Каждое дерево задаёт серию вопросов «if metricx > 5: ... else: ...» и выдаёт ответ на листе. Финальный AQI — среднее ответов всех деревьев.",
        "plain": (
            "<p>Представьте дерево вопросов: «metricx больше 8? ДА → "
            "следующий вопрос: cometkiwi меньше 0.5? ДА → "
            "ответ: AQI = 35». Каждое дерево обучено на случайной "
            "подвыборке данных, поэтому деревья получаются разные. "
            "Ответ ансамбля = средняя оценка всех деревьев.</p>"
            "<p>Random Forest умеет ловить нелинейные связи и взаимодействия "
            "между метриками <em>без явного программирования</em>. Минус — "
            "точной формулы у леса нет, только приближённая (см. surrogate).</p>"
        ),
        "pros": ["Ловит нелинейности и взаимодействия.",
                 "Устойчив, редко переобучается.",
                 "Не требует масштабирования фич."],
        "cons": ["Нет аналитической формулы.",
                 "На сегментах вне обучающего распределения может быть нестабилен.",
                 "Тяжелее в инференсе."],
    },
    "M3_HistGB": {
        "title": "M3 · Histogram Gradient Boosting",
        "summary": "Бустинг — серия деревьев, где каждое следующее исправляет ошибки предыдущих. Histogram-вариант быстрый и работает на бин-разбиении значений фич.",
        "plain": (
            "<p>В отличие от Random Forest, где деревья независимы, "
            "в gradient boosting следующее дерево учится <em>дополнять</em> "
            "предыдущие. Первое дерево даёт грубый ответ, второе исправляет "
            "ошибки первого, третье — остаточные ошибки и так далее. "
            "В итоге ансамбль из 100–500 маленьких деревьев.</p>"
            "<p>«Histogram» означает, что для скорости значения фич "
            "разбиваются на 256 бинов перед тренировкой. Делает тренировку "
            "в разы быстрее обычного бустинга.</p>"
        ),
        "pros": ["Часто лучшая точность среди классики (вне нейросетей).",
                 "Быстро тренируется и предсказывает.",
                 "Sklearn-нативный, без доп. библиотек."],
        "cons": ["Сильнее переобучается чем Random Forest при плохой настройке.",
                 "Нет аналитической формулы — surrogate приближение."],
    },
    "M4_LightGBM": {
        "title": "M4 · LightGBM",
        "summary": "Та же идея gradient boosting что в M3, но другая реализация — Microsoft LightGBM. Растит деревья leaf-wise (наиболее перспективный лист), а не уровень за уровнем.",
        "plain": (
            "<p>LightGBM делает то же самое что HistGB — последовательно "
            "добавляет деревья, каждое исправляет ошибки прошлых. "
            "Отличие в стратегии роста: дерево выбирает <em>лист с "
            "наибольшей ошибкой</em> и расщепляет его. Это делает деревья "
            "глубже в нужных местах при том же общем числе листьев.</p>"
            "<p>На практике LightGBM часто чуть точнее и значительно быстрее "
            "других бустингов.</p>"
        ),
        "pros": ["Один из лучших алгоритмов для табличных данных.",
                 "Очень быстрый.",
                 "Хорошо работает с большими наборами фичей."],
        "cons": ["На малых наборах (как наш ~3,450) может переобучаться.",
                 "Зависит от внешней библиотеки.",
                 "Без аналитической формулы."],
    },
    "M5_XGBoost": {
        "title": "M5 · XGBoost",
        "summary": "Ещё один gradient boosting — самая старая «фирменная» реализация. Деревья растут уровень за уровнем (level-wise).",
        "plain": (
            "<p>XGBoost — пионер современных бустингов, до сих пор популярен "
            "на соревнованиях. Идея та же: цепочка деревьев, каждое "
            "исправляет ошибки. Стратегия роста — level-wise: дерево "
            "сбалансированное, все ветки одной глубины.</p>"
            "<p>Часто даёт результаты близкие к LightGBM, иногда чуть "
            "лучше или хуже в зависимости от данных.</p>"
        ),
        "pros": ["Очень зрелый, проверенный на тысячах задач.",
                 "Хорошо работает «из коробки»."],
        "cons": ["Немного медленнее LightGBM.",
                 "Без аналитической формулы."],
    },
    "M6_MLP": {
        "title": "M6 · MLP (нейросеть)",
        "summary": "Многослойная нейросеть: 6 входов → 32 нейрона → 32 нейрона → 1 выход. Активация ReLU. Учится на тех же данных что и остальные.",
        "plain": (
            "<p>MLP (Multi-Layer Perceptron) — простейшая нейросеть. "
            "В нашем случае — два скрытых слоя по 32 нейрона. Каждый нейрон "
            "= маленькая линейная комбинация входов + нелинейная активация "
            "(ReLU обнуляет отрицательные значения, оставляет положительные).</p>"
            "<p>В отличие от деревьев, нейросеть учит <em>сглаженную</em> "
            "функцию — без резких скачков. Может ловить плавные нелинейности. "
            "Маленькая (32 × 32) — не должна сильно переобучаться на "
            "3,450 сегментах.</p>"
            "<p>В отличие от лесов и бустингов, у MLP <em>есть точная "
            "формула</em> (хоть и большая) — это просто матричное "
            "умножение + ReLU + матричное умножение. См. ALL веса в "
            "<code>aqi_artifacts/extracted_formulas.json</code>.</p>"
        ),
        "pros": ["Точная формула экспортируется (несколько матриц весов).",
                 "Гибкая, ловит плавные нелинейности.",
                 "Маленькая → не переобучается."],
        "cons": ["Требует масштабирования входов (StandardScaler).",
                 "Чувствительна к инициализации весов."],
    },
    "M7_KNN": {
        "title": "M7 · K-Nearest Neighbors",
        "summary": "K-ближайших соседей. Не строит формулу — для нового сегмента ищет K (например, 5 или 10) самых похожих в тренировочной базе и усредняет их score.",
        "plain": (
            "<p>KNN — самый «честный» метод: вообще ничего не учит "
            "заранее. На инференсе для нового сегмента он:</p>"
            "<ol>"
            "  <li>Считает расстояние от его 6 метрик до каждого "
            "  тренировочного сегмента.</li>"
            "  <li>Берёт K ближайших.</li>"
            "  <li>Возвращает среднее (или взвешенное среднее) их score.</li>"
            "</ol>"
            "<p>Аналогия: «оценщик квартир, который ищет 5 самых похожих "
            "квартир в архиве и берёт средний их ценник».</p>"
            "<p>KNN не строит никакой обобщённой формулы — он буквально "
            "<em>помнит</em> весь тренировочный набор.</p>"
        ),
        "pros": ["Простой, прозрачный — можно посмотреть какие соседи использовались.",
                 "Не делает предположений о форме связи.",
                 "Хорошо работает на плотных и однородных данных."],
        "cons": ["Медленный на инференсе (надо считать расстояние до всех).",
                 "Чувствителен к масштабу фич (отсюда StandardScaler).",
                 "Плохо обобщает на области, где тренировочных точек мало."],
    },
}


# ---------- HTML rendering ----------

CSS = """
* { box-sizing: border-box; }
body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, sans-serif;
  background: #fafaf7; color: #1a202c; max-width: 1180px; margin: 0 auto;
  padding: 32px 28px 80px; line-height: 1.55; font-size: 15px; }
h1 { font-size: 28px; margin: 0 0 4px; letter-spacing: -0.01em; }
h2 { font-size: 22px; margin: 36px 0 12px; border-bottom: 1px solid #cbd5e0; padding-bottom: 6px; }
h3 { font-size: 17px; margin: 18px 0 8px; }
.subtitle { color: #4a5568; margin-bottom: 28px; font-size: 14px; }
.intro { background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 20px 24px; margin-bottom: 28px; }
.intro p, .group-intro p { margin: 8px 0; }
.intro code, .group-intro code { background: #edf2f7; padding: 1px 5px; border-radius: 3px; font-size: 13px; }
.group-intro { background: #f0f4f8; border-left: 4px solid #2b6cb0; border-radius: 6px; padding: 18px 22px; margin: 24px 0 18px; }
.group-intro h2 { border: none; padding: 0; margin: 0 0 8px; font-size: 20px; }
.formula-card { background: #fff; border: 1px solid #e2e8f0; border-radius: 12px;
  padding: 24px 28px; margin-bottom: 22px; box-shadow: 0 1px 2px rgba(0,0,0,0.03); }
.formula-card h2 { margin-top: 0; border: none; padding: 0; font-size: 19px; color: #2d3748; }
.formula-card .math { background: #f7fafc; padding: 14px 18px; border-left: 3px solid #2b6cb0;
  border-radius: 4px; margin: 12px 0 16px; font-size: 14px; overflow-x: auto;
  font-family: ui-monospace, Menlo, Consolas, monospace; white-space: pre-wrap; }
.section { margin: 10px 0; }
.section strong { color: #2d3748; }
.note { background: #fffbea; border-left: 3px solid #d69e2e; padding: 10px 14px;
  border-radius: 4px; font-size: 14px; margin: 10px 0; }
.weakness { color: #4a5568; font-size: 14px; margin: 10px 0; }
table { border-collapse: collapse; width: 100%; margin: 14px 0; font-size: 14px; }
th, td { padding: 8px 12px; text-align: left; border-bottom: 1px solid #e2e8f0; vertical-align: top; }
th { background: #edf2f7; font-weight: 600; color: #2d3748; }
td.num { font-variant-numeric: tabular-nums; text-align: right;
  font-family: ui-monospace, Menlo, Consolas, monospace; }
.metrics-table { max-width: 100%; }
.metrics-table td:nth-child(4) { font-size: 13px; max-width: 360px; }
.lvl { display: inline-block; font-weight: 600; font-size: 12px; padding: 2px 8px;
  border-radius: 10px; background: #edf2f7; color: #2d3748; }
.lvl-detail { display: block; color: #4a5568; font-size: 12.5px; margin-top: 3px; line-height: 1.4; }
.plots { margin: 14px -4px 4px; text-align: center; }
.plots img { width: 100%; max-width: 1080px; border-radius: 6px; }
.tag { display: inline-block; font-size: 11px; font-weight: 600;
  padding: 2px 8px; border-radius: 10px; margin-left: 6px; vertical-align: middle; }
.tag-lin { background: #e6fffa; color: #234e52; }
.tag-tree { background: #fef5e7; color: #7b341e; }
.tag-net { background: #ebf8ff; color: #2c5282; }
.tag-knn { background: #fed7e2; color: #702459; }
.tag-mqm { background: #fed7d7; color: #742a2a; }
footer { color: #718096; font-size: 12px; margin-top: 40px; text-align: center; }
ul, ol { margin: 8px 0; padding-left: 24px; }
li { margin: 4px 0; }
"""


def fmt_num(x, d=3):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "—"
    return f"{x:.{d}f}"


def render_metrics_table(m):
    a_ps = assess_corr_score(m["pearson_score"])
    a_ss = assess_corr_score(m["spearman_score"])
    a_pm = assess_corr_mqm(m["pearson_mqm"])
    a_sm = assess_corr_mqm(m["spearman_mqm"])
    a_mae = assess_mae(m["mae_score"])
    a_rmse = assess_rmse(m["rmse_score"])
    a_std = assess_std(m["aqi_std"])

    def cell(level, text):
        return f'<td><span class="lvl">{level}</span><br><span class="lvl-detail">{text}</span></td>'

    return f"""
    <table class="metrics-table">
      <thead><tr><th>Показатель</th><th>Значение</th><th>Что это</th><th>Оценка и доверие</th></tr></thead>
      <tbody>
        <tr><td>Pearson r vs human score</td><td class="num">{fmt_num(m['pearson_score'])}</td><td>Линейная корреляция со <code>score</code>.</td>{cell(*a_ps)}</tr>
        <tr><td>Spearman ρ vs human score</td><td class="num">{fmt_num(m['spearman_score'])}</td><td>Ранговая корреляция; устойчива к нелинейностям.</td>{cell(*a_ss)}</tr>
        <tr><td>Pearson r vs MQM penalty</td><td class="num">{fmt_num(m['pearson_mqm'])}</td><td>Должно быть отрицательным.</td>{cell(*a_pm)}</tr>
        <tr><td>Spearman ρ vs MQM penalty</td><td class="num">{fmt_num(m['spearman_mqm'])}</td><td>Ранговая корреляция с MQM penalty.</td>{cell(*a_sm)}</tr>
        <tr><td>MAE vs human score</td><td class="num">{fmt_num(m['mae_score'], 2)}</td><td>Средняя абс. разница AQI и <code>score</code>. Naive baseline = 20.29.</td>{cell(*a_mae)}</tr>
        <tr><td>RMSE vs human score</td><td class="num">{fmt_num(m['rmse_score'], 2)}</td><td>Корень из MSE. Naive baseline = 24.88.</td>{cell(*a_rmse)}</tr>
        <tr><td>AQI mean / std</td><td class="num">{fmt_num(m['aqi_mean'], 2)} / {fmt_num(m['aqi_std'], 2)}</td><td>Стат. предсказаний. score: mean=74.15, std=24.90.</td>{cell(*a_std)}</tr>
        <tr><td>AQI min / max</td><td class="num">{fmt_num(m['aqi_min'], 2)} / {fmt_num(m['aqi_max'], 2)}</td><td>Диапазон. score: 0–100.</td><td>—</td></tr>
      </tbody>
    </table>
    """


def render_linear_card(rec):
    doc = LINEAR_DOCS[rec["id"]]
    formula_str = rec["formula_string"]
    return f"""
    <section class="formula-card" id="{rec['anchor']}">
      <h2>{doc['title']} <span class="tag tag-lin">linear regression</span></h2>
      <div class="section"><strong>Что это:</strong> {doc['summary']}</div>
      <div class="math">{formula_str}</div>
      <h3>Метрики на 600_merged_test (n={rec['n']})</h3>
      {render_metrics_table(rec['metrics'])}
      <h3>Графики</h3>
      <div class="plots"><img src="data:image/png;base64,{rec['plot_b64']}" alt="plots {rec['id']}"></div>
    </section>
    """


def render_metrics_table_for_mqm(m, n):
    """Для моделей предсказывающих MQM/ошибки. Главная метрика — ρ vs MQM
    (должна быть ПОЛОЖИТЕЛЬНОЙ). Со score — должна быть ОТРИЦАТЕЛЬНОЙ.
    MAE/RMSE против score не имеют смысла (шкала другая) — не показываем."""

    def assess_mqm_target(r):
        if r is None or not np.isfinite(r):
            return ("—", "")
        if r < 0:
            return ("неверный знак", "Должно быть положительным (предсказываем MQM напрямую). Сломано.")
        a = abs(r)
        if a < 0.1: return ("на уровне случая", "")
        if a < 0.3: return ("слабая", "Слабая связь с MQM penalty.")
        if a < 0.5: return ("средняя", "Заметно предсказывает MQM.")
        if a < 0.7: return ("хорошая", "Сильно предсказывает MQM.")
        if a < 0.85: return ("высокая", "Очень сильное предсказание.")
        return ("очень высокая", "Подозрительно — проверить на утечку.")

    def assess_score_inverse(r):
        """Для MQM-моделей: ρ со score должна быть ОТРИЦАТЕЛЬНОЙ."""
        if r is None or not np.isfinite(r):
            return ("—", "")
        if r > 0:
            return ("неверный знак", "Должно быть отрицательным (модель предсказывает штраф ⇒ выше предсказание = ниже score).")
        a = abs(r)
        if a < 0.1: return ("на уровне случая", "")
        if a < 0.3: return ("слабая", "")
        if a < 0.5: return ("средняя", "Уровень простых QE.")
        if a < 0.7: return ("хорошая", "Уровень нейро-QE.")
        return ("высокая", "")

    a_pm = assess_mqm_target(m["pearson_mqm"])
    a_sm = assess_mqm_target(m["spearman_mqm"])
    a_ps = assess_score_inverse(m["pearson_score"])
    a_ss = assess_score_inverse(m["spearman_score"])

    def cell(level, text):
        return f'<td><span class="lvl">{level}</span><br><span class="lvl-detail">{text}</span></td>'

    return f"""
    <table class="metrics-table">
      <thead><tr><th>Показатель</th><th>Значение</th><th>Что это</th><th>Оценка и доверие</th></tr></thead>
      <tbody>
        <tr><td><strong>Spearman ρ vs MQM penalty</strong> (главная)</td><td class="num">{fmt_num(m['spearman_mqm'])}</td><td>Ранговая корреляция с реальными ошибками. Должна быть положительной.</td>{cell(*a_sm)}</tr>
        <tr><td>Pearson r vs MQM penalty</td><td class="num">{fmt_num(m['pearson_mqm'])}</td><td>Линейная корреляция с MQM penalty.</td>{cell(*a_pm)}</tr>
        <tr><td>Spearman ρ vs human score</td><td class="num">{fmt_num(m['spearman_score'])}</td><td>Должна быть отрицательной (предсказание штрафа ↔ score).</td>{cell(*a_ss)}</tr>
        <tr><td>Pearson r vs human score</td><td class="num">{fmt_num(m['pearson_score'])}</td><td>Должна быть отрицательной.</td>{cell(*a_ps)}</tr>
        <tr><td>Pred mean / std</td><td class="num">{fmt_num(m['aqi_mean'], 2)} / {fmt_num(m['aqi_std'], 2)}</td><td>Стат. предсказаний. MQM penalty: mean=6.36, std=10.06, median=2.</td><td>—</td></tr>
        <tr><td>Pred min / max</td><td class="num">{fmt_num(m['aqi_min'], 2)} / {fmt_num(m['aqi_max'], 2)}</td><td>Диапазон предсказаний.</td><td>—</td></tr>
      </tbody>
    </table>
    """


def render_b_linear_card(rec):
    doc = LINEAR_DOCS[rec["id"]]
    formula_str = rec.get("formula_string", "")
    return f"""
    <section class="formula-card" id="{rec['anchor']}">
      <h2>{doc['title']} <span class="tag tag-mqm">predicts MQM</span></h2>
      <div class="section"><strong>Что это:</strong> {doc['summary']}</div>
      <div class="math">{formula_str}</div>
      <h3>Метрики на 600_merged_test (n={rec['n']})</h3>
      {render_metrics_table_for_mqm(rec['metrics'], rec['n'])}
      <h3>Графики</h3>
      <div class="plots"><img src="data:image/png;base64,{rec['plot_b64']}" alt="plots {rec['id']}"></div>
    </section>
    """


def render_b_ml_card(rec):
    """ML B-task card — общий шаблон для B1/B2/B3."""
    title = rec["title"]
    summary = rec["summary"]
    plain = rec.get("plain", "")
    pros = "".join(f"<li>{p}</li>" for p in rec.get("pros", []))
    cons = "".join(f"<li>{c}</li>" for c in rec.get("cons", []))
    tag = rec.get("task_tag", "<span class='tag tag-mqm'>predicts MQM</span>")
    return f"""
    <section class="formula-card" id="{rec['anchor']}">
      <h2>{title} {tag}</h2>
      <div class="section"><strong>Что это:</strong> {summary}</div>
      {f'<div class="section">{plain}</div>' if plain else ''}
      {f'<div class="section"><strong>Плюсы:</strong><ul>{pros}</ul></div>' if pros else ''}
      {f'<div class="section"><strong>Минусы:</strong><ul>{cons}</ul></div>' if cons else ''}
      <h3>Метрики на 600_merged_test (n={rec['n']})</h3>
      {render_metrics_table_for_mqm(rec['metrics'], rec['n'])}
      <h3>Графики</h3>
      <div class="plots"><img src="data:image/png;base64,{rec['plot_b64']}" alt="plots {rec['id']}"></div>
    </section>
    """


def render_ml_card(rec):
    doc = ML_DOCS[rec["model_key"]]
    tag_class = {
        "M1_Ridge": "tag-lin",
        "M2_RandomForest": "tag-tree", "M3_HistGB": "tag-tree",
        "M4_LightGBM": "tag-tree", "M5_XGBoost": "tag-tree",
        "M6_MLP": "tag-net", "M7_KNN": "tag-knn",
    }[rec["model_key"]]
    tag_label = {
        "M1_Ridge": "linear",
        "M2_RandomForest": "tree ensemble", "M3_HistGB": "tree ensemble",
        "M4_LightGBM": "tree ensemble", "M5_XGBoost": "tree ensemble",
        "M6_MLP": "neural net", "M7_KNN": "lazy / instance-based",
    }[rec["model_key"]]

    pros = "".join(f"<li>{p}</li>" for p in doc["pros"])
    cons = "".join(f"<li>{c}</li>" for c in doc["cons"])

    return f"""
    <section class="formula-card" id="{rec['anchor']}">
      <h2>{doc['title']} <span class="tag {tag_class}">{tag_label}</span></h2>
      <div class="section"><strong>Что это:</strong> {doc['summary']}</div>
      <div class="section">{doc['plain']}</div>
      <div class="section"><strong>Плюсы:</strong><ul>{pros}</ul></div>
      <div class="section"><strong>Минусы:</strong><ul>{cons}</ul></div>
      <h3>Метрики на 600_merged_test (n={rec['n']})</h3>
      {render_metrics_table(rec['metrics'])}
      <h3>Графики</h3>
      <div class="plots"><img src="data:image/png;base64,{rec['plot_b64']}" alt="plots {rec['id']}"></div>
    </section>
    """


def render_group_intro(group_key):
    doc = GROUP_DOCS[group_key]
    return f"""
    <div class="group-intro">
      <h2>{doc['title']}</h2>
      {doc['intro']}
    </div>
    """


def render_intro(n_kept, n_dropped):
    return f"""
    <div class="intro">
      <p><strong>Что здесь.</strong> Этот отчёт — про формулы и модели,
      которые получены <em>обучением</em>: их веса/правила автоматически
      подобраны на тренировочных данных так, чтобы предсказать
      человеческий <code>score</code>. В отличие от закрытых формул
      F1–F8 (где числа выбраны вручную), здесь алгоритмы сами нашли
      «лучшие» комбинации 6 метрик.</p>

      <p><strong>Почему мы доверяем такой формуле, если она «выучила»
      score?</strong> Это разница между обучением и инференсом:</p>
      <ul>
        <li>На <em>тренировке</em> модели показывали и метрики, и score —
        чтобы она поняла связь.</li>
        <li>На <em>инференсе</em> (включая наш тест на
        <code>600_merged_test.csv</code>) модели подаётся <strong>только
        6 метрик</strong>. Score она не видит — её задача его угадать.</li>
      </ul>
      <p>То же самое делают F1–F8: коэффициенты <code>0.30</code>,
      <code>0.05</code>, <code>0.65</code> в формуле F1 кто-то когда-то
      вручную подобрал именно так, чтобы AQI хорошо коррелировал со
      score. Здесь то же самое, но коэффициенты найдены автоматическим
      алгоритмом.</p>

      <p><strong>Структура отчёта.</strong> Две большие части:</p>

      <p><strong>PART A — модели предсказывающие <code>score</code>:</strong></p>
      <ol>
        <li><strong>Track A</strong> — линейная регрессия (3 регуляризатора × {{full / 4-feat}} = 6 шт.).</li>
        <li><strong>Track B2</strong> — линейная регрессия на расширенном датасете
        (с синтетическими сегментами).</li>
        <li><strong>Track B</strong> — линейная регрессия + предобработка фичей в [0, 1] + синтетика.</li>
        <li><strong>ML zoo M1–M7 task A</strong> — 7 алгоритмов
        (Ridge, RandomForest, HistGB, LightGBM, XGBoost, MLP, KNN).</li>
      </ol>

      <p><strong>PART B — модели предсказывающие MQM penalty / наличие ошибок:</strong></p>
      <ol>
        <li><strong>Track B1</strong> — линейная регрессия с целью <code>mqm_penalty</code> (3 шт.).</li>
        <li><strong>ML zoo task B1</strong> — те же 7 алгоритмов с целью <code>mqm_penalty</code>.</li>
        <li><strong>ML zoo task B2_has_major</strong> — 7 классификаторов: P(есть ли major-ошибка).</li>
        <li><strong>ML zoo task B3_severity</strong> — 7 многоклассовых классификаторов: clean/minor/major.</li>
      </ol>

      <p><strong>Почему MQM-модели важны.</strong> Human <code>score</code> — субъективная
      оценка. <strong>MQM penalty объективнее</strong>: основана на конкретных
      размеченных ошибках. Модели из PART B учатся на этой более «жёсткой» цели и
      могут давать AQI с лучшей реакцией на реальные ошибки в переводе.</p>

      <p>Итого: <strong>{{n_total_formulas}} формул и моделей</strong>.</p>

      <p><strong>Тест-сет:</strong> <code>600_merged_test.csv</code>,
      600 сегментов − {n_dropped} с NaN метриками = <strong>n = {n_kept}</strong>.</p>

      <h3 style="margin-top:18px">Как читать корреляции и метрики ошибки</h3>
      <p><strong>Pearson r</strong> — линейная корреляция (двигаются
      ли AQI и score «по прямой» вместе). ∈ [−1, +1].</p>
      <p><strong>Spearman ρ</strong> — ранговая корреляция (совпадает ли
      порядок сегментов от худшего к лучшему). ∈ [−1, +1]. Главная
      метрика для AQI как скоринга.</p>

      <p><strong>Знак корреляции:</strong> vs <code>score</code> — должен
      быть положительным (AQI растёт со score). vs <code>mqm_penalty</code> —
      должен быть отрицательным (больше ошибок ⇒ ниже AQI).</p>

      <p><strong>Нормы для AQI на segment-level WMT:</strong></p>
      <table style="max-width: 720px">
        <thead><tr><th>|r| или |ρ|</th><th>Уровень</th><th>Контекст</th></tr></thead>
        <tbody>
          <tr><td>< 0.10</td><td>на уровне случая</td><td>Сигнала нет.</td></tr>
          <tr><td>0.10–0.30</td><td>слабая</td><td>Уровень BLEU vs human.</td></tr>
          <tr><td>0.30–0.50</td><td>средняя</td><td>Уровень chrF / простых QE-метрик.</td></tr>
          <tr><td>0.50–0.70</td><td>хорошая</td><td>Уровень нейро-QE (COMET, MetricX).</td></tr>
          <tr><td>0.70–0.85</td><td>высокая</td><td>State-of-the-art segment-level.</td></tr>
          <tr><td>> 0.85</td><td>очень высокая</td><td>Подозрительно — почти всегда утечка.</td></tr>
        </tbody>
      </table>

      <p><strong>MAE</strong> — средняя абсолютная разница (в пунктах)
      между AQI и <code>score</code>. Naive baseline (предсказывать
      медиану 80 для всех) = <strong>20.29</strong>. MAE ≥ 20 значит:
      модель не лучше «одно число для всех».</p>

      <p><strong>RMSE</strong> — корень среднеквадратичной ошибки;
      сильнее штрафует крупные промахи. Naive baseline = <strong>24.88</strong>.</p>

      <p><strong>std(AQI)</strong> — разброс предсказаний. score std = 24.90.
      Если std(AQI) сильно меньше — модель сжимает шкалу.</p>

      <p><strong>Доверие к числу.</strong> При n = {n_kept} разница в
      ρ меньше 0.04 не значима (95% CI). Соседи в comparison-таблице,
      отличающиеся на 2–3 сотых, — статистически неотличимы.</p>
    </div>
    """


def render_comparison(rows, bar_b64):
    by_score = sorted(rows, key=lambda r: -r["metrics"]["spearman_score"])
    by_mqm = sorted(rows, key=lambda r: r["metrics"]["spearman_mqm"])

    def build_table(rs, label):
        head = """
        <table>
          <thead><tr>
            <th>#</th><th>Модель / формула</th>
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
    <section>
      <h2>Сравнение всех моделей и формул</h2>
      <p>Spearman ρ — главная метрика для AQI как ранжирующего скоринга.
      MAE/RMSE сравнимы напрямую — все модели предсказывают <code>score</code>
      в шкале [0, 100].</p>
      {build_table(by_score, 'Сортировка по Spearman ρ vs human score (по убыванию)')}
      {build_table(by_mqm, 'Сортировка по Spearman ρ vs MQM penalty (по возрастанию)')}
      <h3>Общий bar chart</h3>
      <div class="plots"><img src="data:image/png;base64,{bar_b64}" alt="comparison bar"></div>
    </section>
    """


def render_b_comparison(b_rows):
    """Comparison table for PART B models — sorted by ρ vs MQM (descending = positive better)."""
    if not b_rows:
        return ""
    by_mqm = sorted(b_rows, key=lambda r: -r["metrics"]["spearman_mqm"])

    head = """
    <table>
      <thead><tr>
        <th>#</th><th>Модель</th><th>Тип</th>
        <th>Spearman ρ vs MQM</th><th>Pearson r vs MQM</th>
        <th>Spearman ρ vs score</th>
      </tr></thead><tbody>
    """
    body = ""
    type_map = {"track_b1": "linear → MQM", "ml_b1": "ML → MQM",
                "ml_b2": "ML → P(major)", "ml_b3": "ML → severity"}
    for i, r in enumerate(by_mqm, 1):
        mm = r["metrics"]
        body += f"""<tr>
          <td>{i}</td>
          <td><a href="#{r['anchor']}">{r['id']}</a></td>
          <td>{type_map.get(r['group'], r['group'])}</td>
          <td class="num">{fmt_num(mm['spearman_mqm'])}</td>
          <td class="num">{fmt_num(mm['pearson_mqm'])}</td>
          <td class="num">{fmt_num(mm['spearman_score'])}</td>
        </tr>"""

    return f"""
    <section>
      <h2>PART B Comparison — модели предсказывающие MQM/ошибки</h2>
      <p>Сортировка по Spearman ρ vs MQM penalty (по убыванию — выше положительная ρ значит
      лучшее предсказание ошибок). Для контекста показана ρ со score (должна быть отрицательной).</p>
      {head + body + "</tbody></table>"}
    </section>
    """


# ---------- main ----------

def main():
    df_raw = pd.read_csv(TEST_CSV)
    n_total = len(df_raw)
    df = df_raw.dropna(subset=FEAT_COLS).reset_index(drop=True)
    n_kept = len(df)
    n_dropped = n_total - n_kept
    print(f"[data] {n_total} → {n_kept} (dropped {n_dropped} NaN-metric rows)")

    score = df["score"].values.astype(float)
    mqm = (5.0 * df["num_major"].fillna(0) + 1.0 * df["num_minor"].fillna(0)).values.astype(float)

    rows = []

    # --- linear formulas (Track A / B2 / B) ---
    linear_specs = [
        # (id, json_name, transforms, group)
        ("A_ridge",            "A_ridge.json",            False, "track_a"),
        ("A_lasso",            "A_lasso.json",            False, "track_a"),
        ("A_elasticnet",       "A_elasticnet.json",       False, "track_a"),
        ("A_ridge_4feat",      "A_ridge_4feat.json",      False, "track_a"),
        ("A_lasso_4feat",      "A_lasso_4feat.json",      False, "track_a"),
        ("A_elasticnet_4feat", "A_elasticnet_4feat.json", False, "track_a"),
        ("B2_ridge",           "B2_ridge.json",           False, "track_b2"),
        ("B2_lasso",           "B2_lasso.json",           False, "track_b2"),
        ("B2_elasticnet",      "B2_elasticnet.json",      False, "track_b2"),
        ("B_ridge",            "B_ridge.json",            True,  "track_b"),
        ("B_lasso",            "B_lasso.json",            True,  "track_b"),
        ("B_elasticnet",       "B_elasticnet.json",       True,  "track_b"),
    ]

    for fid, jname, transforms, group in linear_specs:
        path = FORMULAS_DIR / jname
        if not path.exists():
            print(f"[skip] missing {path}")
            continue
        spec = json.load(open(path))
        pred = predict_linear(spec, df, transforms)
        m = evaluate(pred, score, mqm)
        plot = make_plots(fid, pred, score, mqm)
        rows.append({
            "id": fid,
            "anchor": fid.replace("_", "-").lower(),
            "kind": "linear",
            "group": group,
            "metrics": m,
            "plot_b64": plot,
            "n": n_kept,
            "formula_string": spec.get("formula_string", ""),
        })
        print(f"  {fid:24s} ρ_score={m['spearman_score']:.3f} ρ_mqm={m['spearman_mqm']:.3f} MAE={m['mae_score']:.2f}")

    # --- sklearn ML zoo (task A only) ---
    ml_specs = [
        ("A_M1_Ridge",        "A_score_reg_M1_Ridge.pkl",        "M1_Ridge"),
        ("A_M2_RandomForest", "A_score_reg_M2_RandomForest.pkl", "M2_RandomForest"),
        ("A_M3_HistGB",       "A_score_reg_M3_HistGB.pkl",       "M3_HistGB"),
        ("A_M4_LightGBM",     "A_score_reg_M4_LightGBM.pkl",     "M4_LightGBM"),
        ("A_M5_XGBoost",      "A_score_reg_M5_XGBoost.pkl",      "M5_XGBoost"),
        ("A_M6_MLP",          "A_score_reg_M6_MLP.pkl",          "M6_MLP"),
        ("A_M7_KNN",          "A_score_reg_M7_KNN.pkl",          "M7_KNN"),
    ]

    for fid, pkl_name, model_key in ml_specs:
        path = MODELS_DIR / pkl_name
        if not path.exists():
            print(f"[skip] missing {path}")
            continue
        with open(path, "rb") as f:
            payload = pickle.load(f)
        pred = predict_pkl(payload, df)
        m = evaluate(pred, score, mqm)
        plot = make_plots(fid, pred, score, mqm)
        rows.append({
            "id": fid,
            "anchor": fid.replace("_", "-").lower(),
            "kind": "ml",
            "model_key": model_key,
            "metrics": m,
            "plot_b64": plot,
            "n": n_kept,
        })
        print(f"  {fid:24s} ρ_score={m['spearman_score']:.3f} ρ_mqm={m['spearman_mqm']:.3f} MAE={m['mae_score']:.2f}")

    # ============== PART B: Models predicting MQM / errors ==============
    b_rows = []

    # NOTE: Track B1 linear formulas (B1_ridge.json etc) actually output AQI_residual
    # (i.e. predicted score), despite the name. The "B1" target transform is applied
    # at training time but the formula_string still produces ~70 + residual. So we
    # treat these as score-predictors and merge them into PART A.

    for fid, jname in [("B1_ridge", "B1_ridge.json"),
                        ("B1_lasso", "B1_lasso.json"),
                        ("B1_elasticnet", "B1_elasticnet.json")]:
        path = FORMULAS_DIR / jname
        if not path.exists():
            continue
        spec = json.load(open(path))
        pred = predict_linear(spec, df, transforms=spec.get("transforms_applied", True))
        m = evaluate(pred, score, mqm)
        plot = make_plots(fid, pred, score, mqm)
        # add to PART A 'rows' (score-predictor)
        rows.append({
            "id": fid,
            "anchor": fid.replace("_", "-").lower(),
            "kind": "linear",
            "group": "track_b1_as_score",
            "metrics": m,
            "plot_b64": plot,
            "n": n_kept,
            "formula_string": spec.get("formula_string", ""),
        })
        # also register simple doc
        LINEAR_DOCS[fid] = {
            "title": f"{fid} (Track B1 · {fid.split('_')[1]} · target = MQM transform → score)",
            "group": "track_b1_as_score",
            "summary": "Линейная регрессия с квантильной трансформацией MQM penalty при тренировке. На инференсе выдаёт AQI_residual + LP_offset (де-факто score). Не путать с B1 ML zoo, которые предсказывают MQM напрямую.",
        }
        print(f"  {fid:24s} ρ_score={m['spearman_score']:.3f} ρ_mqm={m['spearman_mqm']:.3f} MAE={m['mae_score']:.2f}  (linear, outputs score)")

    # B1 ML zoo (predict MQM penalty regression)
    b1_ml = [
        ("B1_M1_Ridge",        "B1_mqm_penalty_reg_M1_Ridge.pkl",        "Ridge"),
        ("B1_M2_RandomForest", "B1_mqm_penalty_reg_M2_RandomForest.pkl", "Random Forest"),
        ("B1_M3_HistGB",       "B1_mqm_penalty_reg_M3_HistGB.pkl",       "Histogram Gradient Boosting"),
        ("B1_M4_LightGBM",     "B1_mqm_penalty_reg_M4_LightGBM.pkl",     "LightGBM"),
        ("B1_M5_XGBoost",      "B1_mqm_penalty_reg_M5_XGBoost.pkl",      "XGBoost"),
        ("B1_M6_MLP",          "B1_mqm_penalty_reg_M6_MLP.pkl",          "MLP"),
        ("B1_M7_KNN",          "B1_mqm_penalty_reg_M7_KNN.pkl",          "K-Nearest Neighbors"),
    ]
    for fid, pkl_name, alg_name in b1_ml:
        path = MODELS_DIR / pkl_name
        if not path.exists():
            continue
        payload = pickle.load(open(path, "rb"))
        pred = predict_pkl_raw(payload, df)
        m = evaluate(pred, score, mqm)
        plot = make_plots_for_mqm(fid, pred, score, mqm)
        b_rows.append({
            "id": fid,
            "anchor": fid.replace("_", "-").lower(),
            "kind": "b_ml",
            "group": "ml_b1",
            "title": f"{fid} · {alg_name}",
            "summary": f"{alg_name} обученный предсказывать MQM penalty (5·major + 1·minor) по 6 метрикам.",
            "task_tag": "<span class='tag tag-mqm'>predicts MQM</span>",
            "metrics": m,
            "plot_b64": plot,
            "n": n_kept,
        })
        print(f"  {fid:24s} ρ_mqm={m['spearman_mqm']:.3f} ρ_score={m['spearman_score']:.3f}  (predicts MQM)")

    # B2 ML zoo (binary has_major) — return P(has_major)
    b2_ml = [
        ("B2_M1_LogReg",       "B2_has_major_clf_M1_LogReg.pkl",       "Logistic Regression"),
        ("B2_M2_RandomForest", "B2_has_major_clf_M2_RandomForest.pkl", "Random Forest"),
        ("B2_M3_HistGB",       "B2_has_major_clf_M3_HistGB.pkl",       "Histogram Gradient Boosting"),
        ("B2_M4_LightGBM",     "B2_has_major_clf_M4_LightGBM.pkl",     "LightGBM"),
        ("B2_M5_XGBoost",      "B2_has_major_clf_M5_XGBoost.pkl",      "XGBoost"),
        ("B2_M6_MLP",          "B2_has_major_clf_M6_MLP.pkl",          "MLP"),
        ("B2_M7_KNN",          "B2_has_major_clf_M7_KNN.pkl",          "K-Nearest Neighbors"),
    ]
    for fid, pkl_name, alg_name in b2_ml:
        path = MODELS_DIR / pkl_name
        if not path.exists():
            continue
        payload = pickle.load(open(path, "rb"))
        pred = predict_proba_pkl(payload, df)
        m = evaluate(pred, score, mqm)
        plot = make_plots_for_mqm(fid, pred, score, mqm)
        b_rows.append({
            "id": fid,
            "anchor": fid.replace("_", "-").lower(),
            "kind": "b_ml",
            "group": "ml_b2",
            "title": f"{fid} · {alg_name}",
            "summary": f"{alg_name} классификатор: предсказывает <strong>вероятность</strong> наличия major-ошибки в сегменте. P(has_major) ∈ [0, 1].",
            "task_tag": "<span class='tag tag-mqm'>P(has_major)</span>",
            "metrics": m,
            "plot_b64": plot,
            "n": n_kept,
        })
        print(f"  {fid:24s} ρ_mqm={m['spearman_mqm']:.3f} ρ_score={m['spearman_score']:.3f}  (P(has_major))")

    # B3 ML zoo (3-class severity) — return expected class index
    b3_ml = [
        ("B3_M1_LogReg",       "B3_severity_3cls_M1_LogReg.pkl",       "Logistic Regression"),
        ("B3_M2_RandomForest", "B3_severity_3cls_M2_RandomForest.pkl", "Random Forest"),
        ("B3_M3_HistGB",       "B3_severity_3cls_M3_HistGB.pkl",       "Histogram Gradient Boosting"),
        ("B3_M4_LightGBM",     "B3_severity_3cls_M4_LightGBM.pkl",     "LightGBM"),
        ("B3_M5_XGBoost",      "B3_severity_3cls_M5_XGBoost.pkl",      "XGBoost"),
        ("B3_M6_MLP",          "B3_severity_3cls_M6_MLP.pkl",          "MLP"),
        ("B3_M7_KNN",          "B3_severity_3cls_M7_KNN.pkl",          "K-Nearest Neighbors"),
    ]
    for fid, pkl_name, alg_name in b3_ml:
        path = MODELS_DIR / pkl_name
        if not path.exists():
            continue
        payload = pickle.load(open(path, "rb"))
        pred = predict_expected_class(payload, df)
        m = evaluate(pred, score, mqm)
        plot = make_plots_for_mqm(fid, pred, score, mqm)
        b_rows.append({
            "id": fid,
            "anchor": fid.replace("_", "-").lower(),
            "kind": "b_ml",
            "group": "ml_b3",
            "title": f"{fid} · {alg_name}",
            "summary": f"{alg_name} 3-классовый классификатор (clean/major/minor). Выходим в expected class index = взвешенное ожидание.",
            "task_tag": "<span class='tag tag-mqm'>severity 3-class</span>",
            "metrics": m,
            "plot_b64": plot,
            "n": n_kept,
        })
        print(f"  {fid:24s} ρ_mqm={m['spearman_mqm']:.3f} ρ_score={m['spearman_score']:.3f}  (severity)")

    # --- render HTML ---
    bar_b64 = make_comparison_bar(rows)

    parts = []
    linear_rows = [r for r in rows if r["kind"] == "linear"]
    ml_rows = [r for r in rows if r["kind"] == "ml"]

    # ===== PART A header =====
    parts.append("""
    <div style="background:#ebf8ff;border-left:4px solid #2b6cb0;padding:18px 22px;border-radius:6px;margin:30px 0 20px;">
      <h2 style="margin:0;border:none;padding:0;color:#2c5282">PART A — модели предсказывающие human score</h2>
      <p style="margin:6px 0 0;color:#4a5568;font-size:14px">19 моделей. Все обучены минимизировать разницу с человеческой оценкой <code>score</code>.
      Главная метрика — Spearman ρ vs human score (положительная, выше = лучше).</p>
    </div>
    """)

    for grp in ("track_a", "track_b2", "track_b", "track_b1_as_score"):
        members = [r for r in linear_rows if r["group"] == grp]
        if not members:
            continue
        parts.append(render_group_intro(grp))
        for r in members:
            parts.append(render_linear_card(r))

    if ml_rows:
        parts.append(render_group_intro("ml_zoo"))
        for r in ml_rows:
            parts.append(render_ml_card(r))

    # ===== PART B header =====
    parts.append("""
    <div style="background:#fff5f5;border-left:4px solid #c53030;padding:18px 22px;border-radius:6px;margin:40px 0 20px;">
      <h2 style="margin:0;border:none;padding:0;color:#742a2a">PART B — модели предсказывающие MQM / ошибки</h2>
      <p style="margin:6px 0 0;color:#4a5568;font-size:14px">""" + str(len(b_rows)) + """ моделей. Они предсказывают не <code>score</code>, а <strong>штраф за ошибки</strong>:
      MQM penalty (B1), вероятность major-ошибки (B2_clf), severity класс (B3).</p>
      <p style="margin:6px 0 0;color:#4a5568;font-size:14px"><strong>Почему это может быть полезнее score.</strong> Человеческий <code>score</code> субъективен —
      зависит от настроения и привычек аннотатора. <strong>MQM penalty объективнее</strong>:
      аннотатор размечает конкретные ошибки в тексте, а штраф считается по жёсткой формуле
      (5 за major + 1 за minor). Эти модели учатся на этой более «жёсткой» цели.</p>
      <p style="margin:6px 0 0;color:#4a5568;font-size:14px"><strong>Важно:</strong> главная метрика для них — <strong>ρ vs MQM penalty</strong>,
      и она должна быть <strong>положительной</strong> (модели предсказывают штраф,
      выше предсказание ⇒ выше реальный штраф). Со <code>score</code> у них
      <strong>отрицательная</strong> корреляция — больше штрафа = ниже качество.</p>
    </div>
    """)

    for grp in ("ml_b1", "ml_b2", "ml_b3"):
        members = [r for r in b_rows if r["group"] == grp]
        if not members:
            continue
        parts.append(render_group_intro(grp))
        for r in members:
            if r["kind"] == "b_linear":
                parts.append(render_b_linear_card(r))
            else:
                parts.append(render_b_ml_card(r))

    intro_html = render_intro(n_kept, n_dropped).replace(
        "{n_total_formulas}", str(len(rows) + len(b_rows))
    )

    html = f"""<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="utf-8">
<title>AQI model-derived formulas — eval on 600_merged_test</title>
<style>{CSS}</style>
</head>
<body>
<h1>AQI: формулы и модели, обученные на данных</h1>
<div class="subtitle">PART A: модели предсказывающие score (19). PART B: модели предсказывающие MQM/ошибки ({len(b_rows)}). Источник — formulas_comp/AQI_FORMULAS_EXTRACTED.md §2–§3.</div>
{intro_html}
{"".join(parts)}
{render_comparison(rows, bar_b64)}
{render_b_comparison(b_rows)}
<footer>Сгенерировано <code>analysis/aqi_model_formulas_report.py</code>.</footer>
</body>
</html>
"""
    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(html, encoding="utf-8")
    print(f"\nwrote {OUT_HTML} ({len(html):,} bytes, {len(rows)} models)")

    print(f"\n{'model':<26} {'r_score':>8} {'ρ_score':>8} {'r_mqm':>8} {'ρ_mqm':>8} {'mae':>7}")
    for r in rows:
        m = r["metrics"]
        print(f"{r['id']:<26} {m['pearson_score']:>8.3f} {m['spearman_score']:>8.3f} "
              f"{m['pearson_mqm']:>8.3f} {m['spearman_mqm']:>8.3f} {m['mae_score']:>7.2f}")


if __name__ == "__main__":
    main()
