"""
HTML report: trained AQI neural models (v1, v2, v3) — eval on 600_merged_test.csv.

These models consume raw text (src/tgt and v3 also ref) plus precomputed metrics,
so there is no closed-form formula. We:
  1. Precompute embeddings + meta features for the 600 test segments.
  2. Run inference using saved fold ensembles (v2/v3) and the v1 head.
  3. Compute Pearson/Spearman/MAE/RMSE vs `score` and vs MQM penalty.
  4. Render a self-contained HTML with one section per model + final comparison.
"""

from __future__ import annotations

import base64
import io
import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
TEST_CSV = ROOT / "data" / "600_merged_test.csv"
CACHE = ROOT / "aqi_artifacts" / "test600_embeddings.npz"
OUT_HTML = ROOT / "final_reports" / "aqi_neural_models_report.html"

V1_PT = ROOT / "aqi_artifacts" / "neural" / "aqi_neural_head.pt"
V2_PT = ROOT / "aqi_artifacts" / "neural_v2" / "fold_models.pt"
V3_PT = ROOT / "aqi_artifacts" / "neural_v3" / "fold_models.pt"

FEAT_COLS = ["bert_xxl_f1", "chrf", "cometkiwi_xxl",
             "metricx_hybrid_xxl", "ter", "xcomet"]

PAIR_MODEL = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
SEP_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

# v3 was trained with these in this order (built dynamically from training set)
V3_LANG_PAIRS = ["cs-de_DE", "en-cs_CZ", "en-es", "en-et_EE", "en-ru_RU"]
V3_DOMAINS = ["literary", "news", "unknown"]  # exact training ordering
V2_LANG_PAIRS = V3_LANG_PAIRS  # v2 used same training corpus


# ---------- Precompute (test set) ----------

def mean_pool(token_emb, attn_mask):
    mask = attn_mask.unsqueeze(-1).float()
    return (token_emb * mask).sum(1) / mask.sum(1).clamp(min=1e-9)


def encode_pairs(srcs, tgts, device, batch=16, max_seq=192):
    from transformers import AutoModel, AutoTokenizer
    print(f"[pair encode] {PAIR_MODEL}")
    tok = AutoTokenizer.from_pretrained(PAIR_MODEL)
    model = AutoModel.from_pretrained(PAIR_MODEL).to(device).eval()
    sep = tok.sep_token if tok.sep_token else "</s>"
    out = []
    n = len(srcs)
    for i in range(0, n, batch):
        bs, bt = srcs[i:i + batch], tgts[i:i + batch]
        text = [f"{s} {sep} {sep} {t}" for s, t in zip(bs, bt)]
        enc = tok(text, padding=True, truncation=True, max_length=max_seq,
                  return_tensors="pt").to(device)
        with torch.no_grad():
            o = model(**enc)
        out.append(mean_pool(o.last_hidden_state, enc["attention_mask"])
                   .cpu().numpy().astype(np.float32))
        if (i // batch) % 10 == 0:
            print(f"  pair {i + len(bs)}/{n}")
    return np.concatenate(out, 0)


def encode_sep(texts, model, batch=64):
    return model.encode(texts, batch_size=batch, show_progress_bar=False,
                        convert_to_numpy=True, normalize_embeddings=True
                        ).astype(np.float32)


def precompute_test(df, device):
    if CACHE.exists():
        print(f"[cache hit] {CACHE}")
        return dict(np.load(CACHE, allow_pickle=True))

    from sentence_transformers import SentenceTransformer
    print(f"[precompute] n={len(df)}")
    src = df["src_text"].astype(str).tolist()
    tgt = df["sys_text"].astype(str).tolist()
    ref = df["ref_text"].astype(str).tolist()

    sep = SentenceTransformer(SEP_MODEL, device=device)
    sep.max_seq_length = 128
    print("[sep encode] src")
    src_sep = encode_sep(src, sep)
    print("[sep encode] tgt")
    tgt_sep = encode_sep(tgt, sep)
    print("[sep encode] ref")
    ref_sep = encode_sep(ref, sep)
    pair_emb = encode_pairs(src, tgt, device)
    pair_emb = pair_emb / (np.linalg.norm(pair_emb, axis=1, keepdims=True) + 1e-9)

    out = {"pair_emb": pair_emb, "src_sep": src_sep,
           "tgt_sep": tgt_sep, "ref_sep": ref_sep}
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE, **out)
    print(f"[cache write] {CACHE}")
    return out


# ---------- Feature builders ----------

def metrics_array(df):
    m = df[FEAT_COLS].copy()
    return m.fillna(m.mean()).values.astype(np.float32)


def lp_onehot(df, lp_list):
    pair = (df["src_lang"].astype(str) + "-" + df["tgt_lang"].astype(str)).values
    out = np.zeros((len(df), len(lp_list)), dtype=np.float32)
    for i, p in enumerate(pair):
        if p in lp_list:
            out[i, lp_list.index(p)] = 1.0
    return out


def domain_onehot(df, dom_list):
    dom = df["domain"].astype(str).fillna("unknown").values
    out = np.zeros((len(df), len(dom_list)), dtype=np.float32)
    for i, d in enumerate(dom):
        if d in dom_list:
            out[i, dom_list.index(d)] = 1.0
    return out


def length_feats_v2(df):
    s = np.array([len(x) for x in df["src_text"].astype(str)], dtype=np.float32)
    t = np.array([len(x) for x in df["sys_text"].astype(str)], dtype=np.float32)
    ratio = (t + 1) / (s + 1)
    return np.stack([s, t, ratio], axis=1).astype(np.float32)


def length_feats_v3(df):
    s = np.array([len(x) for x in df["src_text"].astype(str)], dtype=np.float32)
    t = np.array([len(x) for x in df["sys_text"].astype(str)], dtype=np.float32)
    r = np.array([len(x) for x in df["ref_text"].astype(str)], dtype=np.float32)
    return np.stack([s, t, r,
                     (t + 1) / (s + 1),
                     (t + 1) / (r + 1),
                     (s + 1) / (r + 1)], axis=1).astype(np.float32)


def err_feats_from_test(df):
    """v3 was trained on (avg n_minor, avg n_major, total_chars, has_errors).
    Test set has num_minor / num_major / has_errors directly. total_chars unknown → 0.
    NOTE: this introduces label leakage (annotator counts).
    """
    out = np.zeros((len(df), 4), dtype=np.float32)
    out[:, 0] = df["num_minor"].fillna(0).values
    out[:, 1] = df["num_major"].fillna(0).values
    out[:, 2] = 0.0  # total marked chars not available in test set
    out[:, 3] = df["has_errors"].fillna(0).values
    return out


def build_v2_features(emb, df):
    s, t = emb["src_sep"], emb["tgt_sep"]
    cos_st = (s * t).sum(1, keepdims=True).astype(np.float32)
    return np.concatenate([
        emb["pair_emb"], s, t, np.abs(s - t), s * t,
        cos_st,
        length_feats_v2(df),
        lp_onehot(df, V2_LANG_PAIRS),
        metrics_array(df),
    ], axis=1).astype(np.float32)


def build_v3_features(emb, df, dom_list, use_err=True):
    s, t, r = emb["src_sep"], emb["tgt_sep"], emb["ref_sep"]
    cos_all = np.stack([
        (s * t).sum(1), (r * t).sum(1), (s * r).sum(1)
    ], axis=1).astype(np.float32)
    parts = [
        emb["pair_emb"], s, t, r,
        np.abs(s - t), s * t, np.abs(r - t), r * t,
        cos_all,
        length_feats_v3(df),
        lp_onehot(df, V3_LANG_PAIRS),
        domain_onehot(df, dom_list),
        metrics_array(df),
    ]
    if use_err:
        parts.append(err_feats_from_test(df))
    return np.concatenate(parts, axis=1).astype(np.float32)


# ---------- Models ----------

class FusionHead(nn.Module):
    def __init__(self, emb_dim, n_metrics, hidden=256, dropout=0.2):
        super().__init__()
        in_dim = 4 * emb_dim + n_metrics
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, src, tgt, metrics):
        diff = (src - tgt).abs()
        prod = src * tgt
        return self.net(torch.cat([src, tgt, diff, prod, metrics], dim=-1)).squeeze(-1)


class ResHead(nn.Module):
    def __init__(self, in_dim, hidden, n_blocks, dropout):
        super().__init__()
        self.proj = nn.Linear(in_dim, hidden)
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(hidden),
                nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout),
                nn.Linear(hidden, hidden), nn.Dropout(dropout),
            ) for _ in range(n_blocks)
        ])
        self.head = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden // 2), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, x):
        h = self.proj(x)
        for blk in self.blocks:
            h = h + blk(h)
        return self.head(h).squeeze(-1)


# ---------- Inference ----------

def infer_v1(emb, df, device):
    bundle = torch.load(V1_PT, map_location="cpu", weights_only=False)
    cfg = bundle["config"]
    norm = bundle["norm"]
    m_mean = np.array(norm["metrics_mean"], dtype=np.float32)
    m_std = np.array(norm["metrics_std"], dtype=np.float32)
    s_mean, s_std = float(norm["score_mean"]), float(norm["score_std"])

    metrics = metrics_array(df)
    metrics_n = (metrics - m_mean) / m_std

    model = FusionHead(cfg["emb_dim"], cfg["n_metrics"],
                       hidden=cfg["hidden"], dropout=cfg["dropout"]).to(device)
    model.load_state_dict(bundle["state_dict"])
    model.eval()

    src = torch.from_numpy(emb["src_sep"]).to(device)
    tgt = torch.from_numpy(emb["tgt_sep"]).to(device)
    met = torch.from_numpy(metrics_n).to(device)
    with torch.no_grad():
        pred_n = model(src, tgt, met).cpu().numpy()
    return pred_n * s_std + s_mean


def infer_fold_ensemble(X, bundle, device):
    params = bundle["best_params"]
    in_dim = bundle["feature_dim"]
    preds = []
    for state, norm in zip(bundle["fold_states"], bundle["fold_norms"]):
        mu = np.array(norm["mu_x"], dtype=np.float32)
        sd = np.array(norm["sd_x"], dtype=np.float32)
        Xn = ((X - mu) / sd).astype(np.float32)
        m = ResHead(in_dim, params["hidden"], params["n_blocks"], params["dropout"]).to(device)
        m.load_state_dict(state)
        m.eval()
        with torch.no_grad():
            p_n = m(torch.from_numpy(Xn).to(device)).cpu().numpy()
        preds.append(p_n * norm["y_sd"] + norm["y_mu"])
    return np.mean(preds, axis=0)


def infer_v2(emb, df, device):
    bundle = torch.load(V2_PT, map_location="cpu", weights_only=False)
    X = build_v2_features(emb, df)
    if X.shape[1] != bundle["feature_dim"]:
        raise RuntimeError(f"v2 feature dim mismatch: built {X.shape[1]}, bundle {bundle['feature_dim']}")
    return infer_fold_ensemble(X, bundle, device)


def infer_v3(emb, df, device, dom_list, use_err):
    bundle = torch.load(V3_PT, map_location="cpu", weights_only=False)
    X = build_v3_features(emb, df, dom_list, use_err=use_err)
    if X.shape[1] != bundle["feature_dim"]:
        raise RuntimeError(
            f"v3 feature dim mismatch: built {X.shape[1]}, bundle {bundle['feature_dim']} (use_err={use_err})"
        )
    return infer_fold_ensemble(X, bundle, device)


# ---------- Eval ----------

def evaluate(name, aqi, score, mqm):
    aqi, score, mqm = (np.asarray(a, dtype=float) for a in (aqi, score, mqm))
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


# ---------- Plots ----------

def fig_to_b64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def make_model_plots(name, aqi, score, mqm):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    ax = axes[0]
    ax.scatter(score, aqi, s=10, alpha=0.45, color="#2b6cb0", edgecolors="none")
    lo, hi = min(score.min(), aqi.min()), max(score.max(), aqi.max())
    ax.plot([lo, hi], [lo, hi], "r--", lw=0.8)
    ax.set_xlabel("human score")
    ax.set_ylabel("predicted AQI")
    ax.set_title(f"{name}  predicted vs human score")
    ax.grid(True, alpha=0.25)

    ax = axes[1]
    ax.scatter(mqm, aqi, s=10, alpha=0.45, color="#c53030", edgecolors="none")
    ax.set_xlabel("MQM penalty (5·major + 1·minor)")
    ax.set_ylabel("predicted AQI")
    ax.set_title(f"{name}  predicted vs MQM penalty")
    ax.grid(True, alpha=0.25)

    ax = axes[2]
    ax.hist(aqi, bins=40, color="#4a5568", alpha=0.85)
    ax.set_xlabel("predicted AQI")
    ax.set_ylabel("count")
    ax.set_title(f"{name}  distribution")
    ax.grid(True, alpha=0.25)

    fig.tight_layout()
    return fig_to_b64(fig)


def make_comparison_bar(rows):
    names = [r["id"] for r in rows]
    s_score = [r["metrics"]["spearman_score"] for r in rows]
    s_mqm = [r["metrics"]["spearman_mqm"] for r in rows]

    fig, ax = plt.subplots(figsize=(11, 5))
    x = np.arange(len(names))
    w = 0.4
    ax.bar(x - w / 2, s_score, w, label="Spearman ρ vs human score", color="#2b6cb0")
    ax.bar(x + w / 2, [-v for v in s_mqm], w, label="−Spearman ρ vs MQM penalty", color="#c53030")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right")
    ax.axhline(0, color="#000", lw=0.5)
    ax.set_ylabel("Spearman ρ  (higher = stronger agreement)")
    ax.set_title("Comparison — Spearman ρ across neural models")
    ax.legend()
    ax.grid(True, alpha=0.25, axis="y")
    fig.tight_layout()
    return fig_to_b64(fig)


# ---------- HTML ----------

CSS = """
* { box-sizing: border-box; }
body {
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, sans-serif;
  background: #fafaf7; color: #1a202c;
  max-width: 1180px; margin: 0 auto;
  padding: 32px 28px 80px; line-height: 1.55; font-size: 15px;
}
h1 { font-size: 28px; margin: 0 0 4px; letter-spacing: -0.01em; }
h2 { font-size: 22px; margin: 36px 0 12px; border-bottom: 1px solid #cbd5e0; padding-bottom: 6px; }
h3 { font-size: 17px; margin: 18px 0 8px; }
.subtitle { color: #4a5568; margin-bottom: 28px; font-size: 14px; }
.intro { background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 20px 24px; margin-bottom: 28px; }
.intro p { margin: 8px 0; }
.intro code { background: #edf2f7; padding: 1px 5px; border-radius: 3px; font-size: 13px; }
.model-card { background: #fff; border: 1px solid #e2e8f0; border-radius: 12px;
  padding: 26px 30px; margin-bottom: 26px; box-shadow: 0 1px 2px rgba(0,0,0,0.03); }
.model-card h2 { margin-top: 0; border: none; padding: 0; font-size: 21px; color: #2d3748; }
.arch { background: #f7fafc; padding: 14px 18px; border-left: 3px solid #2b6cb0;
  border-radius: 4px; margin: 12px 0 18px; font-size: 14px; font-family: ui-monospace, Menlo, Consolas, monospace; white-space: pre-wrap; }
.section { margin: 12px 0; }
.section strong { color: #2d3748; }
.note { background: #fffbea; border-left: 3px solid #d69e2e; padding: 10px 14px;
  border-radius: 4px; font-size: 14px; margin: 10px 0; }
.weakness { color: #4a5568; font-size: 14px; margin: 10px 0; }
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
.tag { display: inline-block; font-size: 11px; font-weight: 600;
  padding: 2px 8px; border-radius: 10px; margin-left: 6px; vertical-align: middle; }
.tag-ok { background: #c6f6d5; color: #22543d; }
.tag-warn { background: #feebc8; color: #7b341e; }
.tag-leak { background: #fed7d7; color: #742a2a; }
footer { color: #718096; font-size: 12px; margin-top: 40px; text-align: center; }
"""


def fmt_num(x, d=3):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "—"
    return f"{x:.{d}f}"


# Naive baselines on this test set
NAIVE_MAE = 20.29
NAIVE_RMSE = 24.88
SCORE_STD = 24.90

def assess_corr_score(r):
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
        return ("средняя", "Заметная связь. Уровень простых QE-метрик типа BLEU/chrF.")
    if a < 0.7:
        return ("хорошая", "Сильная связь. Уровень нейро-QE метрик (COMET/MetricX).")
    if a < 0.85:
        return ("высокая", "Очень сильная. Близко к state-of-the-art segment-level.")
    return ("очень высокая", "Подозрительно высоко на segment-level — проверить на утечку меток.")

def assess_corr_mqm(r):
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
        return ("высокая", "Очень сильный сигнал. На segment-level — подозрительно.")
    return ("очень высокая", "На segment-level почти всегда утечка (например num_major/num_minor подаются на вход).")

def assess_mae(mae):
    if mae is None or not np.isfinite(mae):
        return ("—", "")
    if mae > NAIVE_MAE - 0.5:
        return ("≥ naive", f"MAE ≥ naive ({NAIVE_MAE:.1f}). Не лучше предсказания медианы.")
    if mae > NAIVE_MAE * 0.85:
        return ("чуть лучше naive", f"Незначительно лучше naive ({NAIVE_MAE:.1f}).")
    if mae > 14:
        return ("средне", f"Лучше naive ({NAIVE_MAE:.1f}), точность ограниченная.")
    if mae > 10:
        return ("хорошо", "Заметно лучше naive baseline.")
    return ("очень хорошо", "Близко к шуму аннотаторов (5–8 пунктов).")

def assess_rmse(rmse):
    if rmse is None or not np.isfinite(rmse):
        return ("—", "")
    if rmse > NAIVE_RMSE - 0.5:
        return ("≥ naive", f"RMSE ≥ naive ({NAIVE_RMSE:.1f}). Не лучше mean-предиктора.")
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
        return ("сильно сжато", f"std AQI = {ratio:.2f} × std(score). Шкала зажата — даже при хорошей ρ MAE будет большой.")
    if ratio < 0.5:
        return ("сжато", f"std AQI = {ratio:.2f} × std(score). Заметная компрессия.")
    if ratio < 0.8:
        return ("умеренно сжато", f"std AQI = {ratio:.2f} × std(score). Лёгкая компрессия (типично для регрессии под MSE).")
    if ratio < 1.3:
        return ("совпадает", f"std AQI ≈ std(score) ({ratio:.2f}×).")
    return ("раздуто", f"std AQI = {ratio:.2f} × std(score). Преувеличен разброс.")


MODEL_DOC = {
    "neural v1": {
        "tag": '<span class="tag tag-ok">no leakage</span>',
        "summary": (
            "Самая простая из трёх. Берёт src и tgt, прогоняет через "
            "замороженный MiniLM (multilingual MiniLM-L12) — получает по "
            "384-мерному вектору на каждое предложение. Соединяет четыре "
            "представления (src, tgt, |src−tgt|, src·tgt) с 6 числовыми "
            "QE-метриками и подаёт на маленький MLP с одним скрытым слоем. "
            "MLP учится отображать всё это в скаляр-AQI."
        ),
        "arch": (
            "src ─MiniLM─→ src_emb (384)\n"
            "tgt ─MiniLM─→ tgt_emb (384)\n"
            "x = [src_emb, tgt_emb, |src−tgt|, src·tgt, metrics_6]   # 1542-d\n"
            "MLP: Linear(1542→256) → GELU → Dropout(0.2)\n"
            "     → Linear(256→128) → GELU → Dropout(0.2)\n"
            "     → Linear(128→1)\n"
            "loss: MSE на нормализованном score; HuberLoss в обучении."
        ),
        "why": (
            "Late fusion: эмбеддинги делают «семантическую» часть, метрики "
            "приносят сигнал, который тяжело вытащить только из эмбеддингов "
            "(MetricX/XCOMET — это уже специально натренированные оценщики). "
            "Маленькая голова не переобучается на 3450 сегментах. Замороженный "
            "энкодер делает обучение быстрым и память маленькой."
        ),
        "pros": [
            "Не использует ground-truth ошибки — нет утечки.",
            "Самая быстрая, минимум параметров.",
            "Вход совпадает с тем, что есть на новых данных без доп. разметки.",
        ],
        "cons": [
            "Не использует ссылочный перевод (ref) — теряет полезный сигнал.",
            "Один train run, без CV-ансамбля и Optuna — менее устойчив.",
            "Нет cross-encoded представления пары src+tgt — only late fusion.",
        ],
    },
    "neural v2": {
        "tag": '<span class="tag tag-ok">no leakage</span>',
        "summary": (
            "Расширение v1: добавляется <em>cross-encoded</em> эмбеддинг пары "
            "[src ⟂ tgt] из multilingual MPNet (768-d) — модель видит не "
            "просто две независимые векторизации, но совместное представление "
            "пары. Плюс косинус src↔tgt, длины, one-hot языковых пар. Голова — "
            "глубокий ResMLP (residual блоки), параметры подобраны Optuna, "
            "финальный прогноз — ансамбль 5 фолдов."
        ),
        "arch": (
            "src,tgt ─MPNet (cross)─→ pair_emb (768)\n"
            "src ─MiniLM─→ s (384);   tgt ─MiniLM─→ t (384)\n"
            "x = [pair_emb, s, t, |s−t|, s·t, cos(s,t), len_feats(3),\n"
            "     lp_onehot(5), metrics_6]   # 2319-d\n"
            "ResHead: Linear(2319→512) → 3× ResBlock(LN+Linear+GELU+DO+Linear+DO)\n"
            "         → LN → Linear(512→256) → GELU → Linear(256→1)\n"
            "Ensemble: 5-fold CV, mean of fold preds.\n"
            "Optuna 60 trials → hidden=512, n_blocks=3, dropout=0.33."
        ),
        "why": (
            "Cross-encoded представление улавливает взаимодействия между "
            "словами src и tgt (translation-aware). Residual блоки увеличивают "
            "ёмкость без vanishing gradients. Ансамбль фолдов снижает "
            "вариацию по данным. Мета-фичи (длина, пара языков) добавляют "
            "контекст, которого нет в эмбеддингах."
        ),
        "pros": [
            "Не использует ground-truth — нет утечки.",
            "Cross-encoded пара — сильнее моделирует переводческую связь.",
            "Ансамбль + Optuna — устойчивее v1.",
        ],
        "cons": [
            "Не использует ref (ссылочный перевод) — упускает сигнал.",
            "Тяжелее в инференсе — нужно прогонять MPNet на каждой паре.",
            "MPNet с длиной 192 токена обрезает длинные сегменты.",
        ],
    },
    "neural v3": {
        "tag": '<span class="tag tag-leak">label leakage</span>',
        "summary": (
            "Полный набор фичей: всё из v2 плюс ref-эмбеддинг (через тот же "
            "MiniLM), парные взаимодействия с ref (|ref−tgt|, ref·tgt), "
            "косинусы (src,tgt), (ref,tgt), (src,ref), длина ref и три "
            "соотношения длин, one-hot домена, и <strong>фичи из ошибок "
            "аннотатора</strong> (n_minor, n_major, has_errors). ResHead "
            "глубже, hidden=1024."
        ),
        "arch": (
            "+ ref ─MiniLM─→ r (384)\n"
            "x = [pair_emb, s, t, r, |s−t|, s·t, |r−t|, r·t,\n"
            "     cos_all(3), len_feats(6), lp_onehot(5), dom_onehot(3),\n"
            "     metrics_6, err_feats(4)]   # 3483-d\n"
            "ResHead: Linear(3483→1024) → 4× ResBlock → head(512→1)\n"
            "Optuna 80 trials → hidden=1024, n_blocks=4, dropout=0.29."
        ),
        "why": (
            "Если есть ref, использовать его — даёт прямой сигнал про "
            "корректность. err_feats добавляют максимально информативный "
            "сигнал — но именно отсюда и берётся утечка."
        ),
        "pros": [
            "Лучшие табличные числа в исходной работе (Pearson 0.803).",
            "Учитывает референс и домен.",
            "Самая большая ёмкость модели в семействе.",
        ],
        "cons": [
            "<strong>Утечка меток.</strong> err_feats — это статистика по "
            "тем же ошибкам, на основе которых аннотатор и поставил score. "
            "Так что часть «успеха» — это просто пересказ метки. "
            "Без err_feats результат должен упасть к v2-уровню. См. оговорку "
            "ниже.",
            "Ref должен быть всегда доступен на входе.",
            "Тяжелее всех — самая большая голова и больше всего фичей.",
        ],
        "leak_note": (
            "Это <strong>версия с err_feats=ON</strong>, как и в исходном "
            "чекпойнте. На <code>600_merged_test.csv</code> мы используем "
            "<code>num_minor</code>/<code>num_major</code>/<code>has_errors</code> "
            "напрямую — это та же разметка, на основе которой выставлен "
            "<code>score</code>. Соответственно, корреляция здесь — "
            "<strong>верхняя оценка</strong>, не честный generalisation."
        ),
    },
    "neural v3 (no err)": {
        "tag": '<span class="tag tag-warn">no err feats — out-of-distribution для трен. весов</span>',
        "summary": (
            "Тот же чекпойнт v3, но <code>err_feats</code> на входе занулены. "
            "Ablation, чтобы примерно показать, сколько v3 даёт без утечки. "
            "Важно: модель тренировалась с реальными err_feats, поэтому подача "
            "нулей — это OOD-вход и числа недооценивают честный no-err v3."
        ),
        "arch": "Тот же что у v3, err_feats(4) ≡ 0.",
        "why": "Sanity-check: насколько v3 теряет без меток-ошибок.",
        "pros": [
            "Без leakage.",
        ],
        "cons": [
            "Не fair для модели — она училась с настоящими err_feats и теперь "
            "получает нули. Истинный no-err v3 потребует переобучения с "
            "USE_ERROR_FEATS=0 (см. <code>analysis/aqi_neural_train_v3.py</code>).",
        ],
    },
}


def render_model_section(rec, n):
    m = rec["metrics"]
    doc = MODEL_DOC[rec["id"]]
    pros = "".join(f"<li>{p}</li>" for p in doc["pros"])
    cons = "".join(f"<li>{c}</li>" for c in doc["cons"])
    note = ""
    if "leak_note" in doc:
        note = f'<div class="note"><strong>Оговорка про утечку:</strong> {doc["leak_note"]}</div>'

    a_ps = assess_corr_score(m["pearson_score"])
    a_ss = assess_corr_score(m["spearman_score"])
    a_pm = assess_corr_mqm(m["pearson_mqm"])
    a_sm = assess_corr_mqm(m["spearman_mqm"])
    a_mae = assess_mae(m["mae_score"])
    a_rmse = assess_rmse(m["rmse_score"])
    a_std = assess_std(m["aqi_std"])

    def cell(level, text):
        return f'<td><span class="lvl">{level}</span><br><span class="lvl-detail">{text}</span></td>'

    metrics_table = f"""
    <table class="metrics-table">
      <thead><tr><th>Показатель</th><th>Значение</th><th>Что это</th><th>Оценка и доверие</th></tr></thead>
      <tbody>
        <tr><td>Pearson r vs human score</td><td class="num">{fmt_num(m['pearson_score'])}</td><td>Линейная корреляция предсказания со <code>score</code>.</td>{cell(*a_ps)}</tr>
        <tr><td>Spearman ρ vs human score</td><td class="num">{fmt_num(m['spearman_score'])}</td><td>Ранговая корреляция; устойчива к нелинейностям.</td>{cell(*a_ss)}</tr>
        <tr><td>Pearson r vs MQM penalty</td><td class="num">{fmt_num(m['pearson_mqm'])}</td><td>Должно быть отрицательным.</td>{cell(*a_pm)}</tr>
        <tr><td>Spearman ρ vs MQM penalty</td><td class="num">{fmt_num(m['spearman_mqm'])}</td><td>Ранговая корреляция с MQM penalty (отрицательная).</td>{cell(*a_sm)}</tr>
        <tr><td>MAE vs human score</td><td class="num">{fmt_num(m['mae_score'], 2)}</td><td>Средняя абс. разница — модель в шкале [0,100]. Naive baseline (медиана) = 20.29.</td>{cell(*a_mae)}</tr>
        <tr><td>RMSE vs human score</td><td class="num">{fmt_num(m['rmse_score'], 2)}</td><td>Корень из MSE. Naive baseline (среднее) = 24.88.</td>{cell(*a_rmse)}</tr>
        <tr><td>AQI mean / std</td><td class="num">{fmt_num(m['aqi_mean'], 2)} / {fmt_num(m['aqi_std'], 2)}</td><td>Стат предсказаний. score: mean=74.15, std=24.90.</td>{cell(*a_std)}</tr>
        <tr><td>AQI min / max</td><td class="num">{fmt_num(m['aqi_min'], 2)} / {fmt_num(m['aqi_max'], 2)}</td><td>Диапазон. score: 0–100.</td><td>—</td></tr>
      </tbody>
    </table>
    """

    return f"""
    <section class="model-card" id="{rec['anchor']}">
      <h2>{rec['id']} {doc['tag']}</h2>
      <div class="section"><strong>Что это:</strong> {doc['summary']}</div>
      <div class="arch">{doc['arch']}</div>
      <div class="section"><strong>Почему именно так:</strong> {doc['why']}</div>
      <div class="section"><strong>Плюсы:</strong><ul>{pros}</ul></div>
      <div class="section"><strong>Минусы:</strong><ul>{cons}</ul></div>
      {note}
      <h3>Метрики на 600_merged_test (n={n})</h3>
      {metrics_table}
      <h3>Графики</h3>
      <div class="plots"><img src="data:image/png;base64,{rec['plot_b64']}" alt="plots {rec['id']}"></div>
    </section>
    """


def render_comparison(rows, bar_b64):
    by_score = sorted(rows, key=lambda r: -r["metrics"]["spearman_score"])
    by_mqm = sorted(rows, key=lambda r: r["metrics"]["spearman_mqm"])

    def build_table(rs, label):
        head = """
        <table>
          <thead><tr>
            <th>#</th><th>Модель</th>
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
      <h2>Сравнение всех моделей</h2>
      <p>Spearman ρ — главная метрика для AQI как ранжирующего скоринга.
      MAE/RMSE сравнимы напрямую, потому что все модели предсказывают
      <code>score</code> в шкале [0, 100].</p>
      {build_table(by_score, 'Сортировка по Spearman ρ vs human score (по убыванию)')}
      {build_table(by_mqm, 'Сортировка по Spearman ρ vs MQM penalty (по возрастанию — должна быть отрицательной)')}
      <h3>Общий bar chart</h3>
      <div class="plots"><img src="data:image/png;base64,{bar_b64}" alt="comparison bar"></div>
    </section>
    """


def render_intro(n_kept, n_dropped, overlap):
    return f"""
    <div class="intro">
      <p><strong>Что здесь.</strong> Три обученные нейросетевые модели семейства
      AQI: <code>v1</code>, <code>v2</code>, <code>v3</code> — все принимают
      на вход <strong>сырой текст</strong> (src и/или tgt и/или ref) плюс
      6 числовых QE-метрик и предсказывают скаляр-AQI в шкале [0, 100].
      Закрытой формулы у этих моделей нет — это нейросети.</p>

      <p><strong>Тест-сет:</strong> <code>600_merged_test.csv</code>, 600 сегментов −
      {n_dropped} с NaN метриками = <strong>n = {n_kept}</strong>. Пересечение
      ключей <code>(doc_id, system)</code> с тренировочным набором — {overlap}
      строк (т. е. 600−{overlap} сегментов модель раньше не видела).</p>

      <p><strong>Эмбеддинги</strong> прекомпьютили один раз
      (кэш — <code>aqi_artifacts/test600_embeddings.npz</code>): MiniLM-L12
      (мультиязычный) для src/tgt/ref, MPNet — для cross-encoded пары
      [src ⟂ tgt]. Метрики берутся из самого CSV.</p>

      <p><strong>Целевые величины</strong> те же что в closed-form отчёте:
      <code>score</code> (человек) и <code>mqm_penalty = 5·num_major + num_minor</code>.
      AQI должен <strong>положительно</strong> коррелировать со <code>score</code>
      и <strong>отрицательно</strong> — с MQM penalty.</p>

      <p><strong>Важно про v3.</strong> Чекпойнт v3 натренирован с
      <code>USE_ERROR_FEATS=1</code>. Эти фичи берутся из той же разметки, на
      основе которой стоит <code>score</code>, и потому несут утечку. Мы
      показываем оба варианта (с err_feats и с зануленными err_feats) —
      детально см. в карточках моделей.</p>

      <p><strong>Важно про домены.</strong> v2 и v3 тренировались на доменах
      <code>literary</code>, <code>news</code>, <code>unknown</code>. В тест-сете есть
      <code>dialogue</code>, <code>edu</code>, <code>social</code>, <code>speech</code> — для
      этих сегментов domain-one-hot всё-нулевой (out-of-distribution). Поэтому
      числа здесь ниже исходного in-distribution лидерборда из
      <code>formulas_comp/MODELS_FULL_DATA.md</code>.</p>

      <h3 style="margin-top:18px">Как читать корреляции и метрики ошибки</h3>

      <p><strong>Pearson r</strong> — линейная корреляция. Считается так: для каждого сегмента
      берётся пара (предсказанный AQI, score), оценивается насколько они движутся вместе
      по прямой линии. Значение ∈ [−1, +1]. Чувствителен к выбросам и нелинейной шкале.</p>

      <p><strong>Spearman ρ</strong> — ранговая корреляция. Заменяет значения их рангами
      (1, 2, 3, …) и считает Pearson по рангам. Не зависит от шкалы — важен только порядок
      сегментов. Для AQI как <em>скоринга</em> (хочется упорядочить переводы по качеству) —
      это главная метрика. Значение ∈ [−1, +1].</p>

      <p><strong>Знак корреляции:</strong></p>
      <ul>
        <li>vs <code>score</code> (человек): <strong>положительный</strong> — выше AQI ⇒ выше score.</li>
        <li>vs <code>mqm_penalty</code> (штраф за ошибки): <strong>отрицательный</strong> — больше ошибок ⇒ ниже AQI.</li>
        <li>Неверный знак = модель работает наоборот.</li>
      </ul>

      <p><strong>Нормы для AQI на segment-level WMT:</strong></p>
      <table style="max-width: 720px">
        <thead><tr><th>|r| или |ρ|</th><th>Уровень</th><th>Контекст</th></tr></thead>
        <tbody>
          <tr><td>< 0.10</td><td>на уровне случая</td><td>Сигнала нет.</td></tr>
          <tr><td>0.10–0.30</td><td>слабая</td><td>Шум большой. Уровень BLEU vs human.</td></tr>
          <tr><td>0.30–0.50</td><td>средняя</td><td>Уровень chrF / простых QE-метрик.</td></tr>
          <tr><td>0.50–0.70</td><td>хорошая</td><td>Уровень нейро-QE (COMET, MetricX).</td></tr>
          <tr><td>0.70–0.85</td><td>высокая</td><td>State-of-the-art segment-level.</td></tr>
          <tr><td>> 0.85</td><td>очень высокая</td><td>Подозрительно — почти всегда утечка меток.</td></tr>
        </tbody>
      </table>

      <p>Эти пороги — для <em>segment-level</em> (один сегмент = одна точка). На <em>system-level</em>
      (один балл на систему) нормы выше: 0.85+ обычное дело. У нас — segment-level, n={n_kept}.</p>

      <p><strong>MAE (Mean Absolute Error)</strong> — средняя абс. разница AQI и <code>score</code>
      в пунктах. Все нейро-модели предсказывают score напрямую → шкала совпадает,
      MAE интерпретируется. Naive baseline (предсказывать медиану 80 для всех):
      <strong>MAE = 20.29</strong>. MAE ≥ 20 значит: модель не лучше "одно число для всех".</p>

      <p><strong>RMSE</strong> — корень из среднеквадратичной ошибки. Сильнее штрафует крупные
      промахи. Naive baseline (предсказывать среднее 74.15): <strong>RMSE = 24.88</strong>
      (= std(score)).</p>

      <p><strong>AQI std</strong> — std предсказаний. score std = 24.90.
      Если std(AQI) сильно меньше — модель сжимает шкалу: даже с идеальной корреляцией
      MAE будет большим. Регрессия под MSE/Huber всегда немного сжимает (ratio ≈ 0.7).</p>

      <p><strong>Что такое "доверие" к числу.</strong> Корреляция на n=583 имеет confidence
      interval ±~0.04 при ρ ~ 0.5 (95% CI, Fisher z). Разница ρ = 0.50 vs ρ = 0.53 не значима;
      разница ρ = 0.30 vs ρ = 0.50 — значима. Соседние карточки моделей в comparison
      могут быть статистически неотличимы — судить по разрыву ≥ 0.1.</p>
    </div>
    """


def render_html(rows, bar_b64, n_kept, n_dropped, overlap):
    parts = "\n".join(render_model_section(r, n_kept) for r in rows)
    return f"""<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="utf-8">
<title>AQI neural models — eval on 600_merged_test</title>
<style>{CSS}</style>
</head>
<body>
<h1>AQI neural models — оценка на 600_merged_test</h1>
<div class="subtitle">Модели, которые принимают src/tgt/ref + метрики. Закрытой формулы нет. Источник — formulas_comp/MODELS_FULL_DATA.md.</div>
{render_intro(n_kept, n_dropped, overlap)}
{parts}
{render_comparison(rows, bar_b64)}
<footer>Сгенерировано <code>analysis/aqi_neural_models_report.py</code>.</footer>
</body>
</html>
"""


# ---------- Main ----------

def main():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"[device] {device}")

    df_raw = pd.read_csv(TEST_CSV)
    n_total = len(df_raw)
    df = df_raw.dropna(subset=FEAT_COLS).reset_index(drop=True)
    n_kept = len(df)
    n_dropped = n_total - n_kept
    print(f"[data] {n_total} → {n_kept} (dropped {n_dropped} NaN-metric rows)")

    # overlap with train
    train_idx = pd.read_csv(ROOT / "aqi_artifacts" / "neural_v3" / "index.csv")
    train_keys = set(zip(train_idx["doc_id"].astype(str), train_idx["system"].astype(str)))
    test_keys = list(zip(df["doc_id"].astype(str), df["system"].astype(str)))
    overlap = sum(1 for k in test_keys if k in train_keys)
    print(f"[overlap] {overlap} test rows present in v3 training index")

    score = df["score"].values.astype(np.float32)
    mqm = (5.0 * df["num_major"].fillna(0) + 1.0 * df["num_minor"].fillna(0)).values.astype(np.float32)

    emb = precompute_test(df, device)

    # detect v3 domain ordering — depends on what was in train
    # the training set has: literary, news, social (we'll infer at load)
    # try both common orderings
    v3_bundle = torch.load(V3_PT, map_location="cpu", weights_only=False)
    v3_dim = v3_bundle["feature_dim"]
    print(f"[v3] feature_dim={v3_dim}")
    # 3483 expected with USE_ERROR_FEATS=1
    chosen_dom = V3_DOMAINS
    print(f"[v3] using domain ordering: {chosen_dom}")
    test_doms = sorted(set(df["domain"].astype(str).fillna("unknown").tolist()))
    unknowns = [d for d in test_doms if d not in chosen_dom]
    if unknowns:
        print(f"[v3] WARNING: test domains not seen at train (one-hot will be all-zero): {unknowns}")

    rows = []

    # v1
    print("[infer] v1")
    aqi_v1 = infer_v1(emb, df, device)
    rows.append({
        "id": "neural v1",
        "anchor": "v1",
        "metrics": evaluate("v1", aqi_v1, score, mqm),
        "plot_b64": make_model_plots("neural v1", aqi_v1, score, mqm),
    })

    # v2
    print("[infer] v2")
    aqi_v2 = infer_v2(emb, df, device)
    rows.append({
        "id": "neural v2",
        "anchor": "v2",
        "metrics": evaluate("v2", aqi_v2, score, mqm),
        "plot_b64": make_model_plots("neural v2", aqi_v2, score, mqm),
    })

    # v3 with err
    print("[infer] v3 (with err)")
    aqi_v3 = infer_v3(emb, df, device, chosen_dom, use_err=True)
    rows.append({
        "id": "neural v3",
        "anchor": "v3-with-err",
        "metrics": evaluate("v3", aqi_v3, score, mqm),
        "plot_b64": make_model_plots("neural v3 (with err feats)", aqi_v3, score, mqm),
    })

    # v3 no err — zero out err_feats
    print("[infer] v3 (no err — ablation)")
    aqi_v3_noerr = infer_v3_zeroed_err(emb, df, device, chosen_dom)
    rows.append({
        "id": "neural v3 (no err)",
        "anchor": "v3-no-err",
        "metrics": evaluate("v3-noerr", aqi_v3_noerr, score, mqm),
        "plot_b64": make_model_plots("neural v3 (err feats zeroed)", aqi_v3_noerr, score, mqm),
    })

    bar_b64 = make_comparison_bar(rows)
    html = render_html(rows, bar_b64, n_kept, n_dropped, overlap)
    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(html, encoding="utf-8")
    print(f"\nwrote {OUT_HTML} ({len(html):,} bytes)")

    # console summary
    print(f"\n{'model':<28} {'r_score':>9} {'ρ_score':>9} {'r_mqm':>9} {'ρ_mqm':>9} {'mae':>7}")
    for r in rows:
        m = r["metrics"]
        print(f"{r['id']:<28} {m['pearson_score']:>9.3f} {m['spearman_score']:>9.3f} "
              f"{m['pearson_mqm']:>9.3f} {m['spearman_mqm']:>9.3f} {m['mae_score']:>7.2f}")


def infer_v3_zeroed_err(emb, df, device, dom_list):
    bundle = torch.load(V3_PT, map_location="cpu", weights_only=False)
    X = build_v3_features(emb, df, dom_list, use_err=True)
    # zero out the last 4 columns (err_feats)
    X[:, -4:] = 0.0
    return infer_fold_ensemble(X, bundle, device)


if __name__ == "__main__":
    main()
