#!/usr/bin/env python3
"""
v3 precompute: adds reference embedding, extra cosines, ref length feats,
domain one-hot, and (optional) annotator error-count features on top of v2.

Output: aqi_artifacts/neural_v3/embeddings.npz
"""

import json
import os

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoModel, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..'))
CSV = os.path.join(ROOT, 'data', 'wmt25-all-segments-unified.csv')
TEST_CSV = os.path.join(ROOT, 'data', 'batch_1000segs_merged.csv')

OUT_DIR = os.path.join(ROOT, 'aqi_artifacts', 'neural_v3')
os.makedirs(OUT_DIR, exist_ok=True)
OUT_NPZ = os.path.join(OUT_DIR, 'embeddings.npz')
OUT_IDX = os.path.join(OUT_DIR, 'index.csv')

FEATURES = ['bert_xxl_f1', 'chrf', 'cometkiwi_xxl',
            'metricx_hybrid_xxl', 'ter', 'xcomet']

PAIR_MODEL = 'sentence-transformers/paraphrase-multilingual-mpnet-base-v2'
SEP_MODEL = 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'
BATCH_PAIR = 16
BATCH_SEP = 64
MAX_SEQ = 192


def mean_pool(token_emb, attn_mask):
    mask = attn_mask.unsqueeze(-1).float()
    summed = (token_emb * mask).sum(1)
    counts = mask.sum(1).clamp(min=1e-9)
    return summed / counts


def encode_pairs(srcs, tgts, device, model_name=PAIR_MODEL):
    print(f'[pair encode] {model_name}')
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device).eval()
    sep = tok.sep_token if tok.sep_token else '</s>'

    embs = []
    n = len(srcs)
    for i in range(0, n, BATCH_PAIR):
        batch_s = srcs[i:i + BATCH_PAIR]
        batch_t = tgts[i:i + BATCH_PAIR]
        pair_text = [f'{s} {sep} {sep} {t}' for s, t in zip(batch_s, batch_t)]
        enc = tok(pair_text, padding=True, truncation=True,
                  max_length=MAX_SEQ, return_tensors='pt').to(device)
        with torch.no_grad():
            out = model(**enc)
        pooled = mean_pool(out.last_hidden_state, enc['attention_mask'])
        pooled = pooled.cpu().numpy().astype(np.float32)
        embs.append(pooled)
        if (i // BATCH_PAIR) % 25 == 0:
            print(f'  pair {i + len(batch_s)}/{n}')
    return np.concatenate(embs, 0)


def parse_errors(s):
    """Return (n_minor, n_major, total_marked_chars, has_errors). NaN-safe."""
    if not isinstance(s, str) or not s.strip():
        return 0.0, 0.0, 0.0, 0.0
    try:
        items = json.loads(s)
    except Exception:
        return 0.0, 0.0, 0.0, 0.0
    if not isinstance(items, list):
        return 0.0, 0.0, 0.0, 0.0
    n_minor = 0
    n_major = 0
    total_chars = 0
    for it in items:
        if not isinstance(it, dict):
            continue
        sev = str(it.get('severity', '')).lower()
        if sev == 'minor':
            n_minor += 1
        elif sev == 'major':
            n_major += 1
        try:
            si = int(it.get('start_i', 0))
            ei = int(it.get('end_i', 0))
            total_chars += max(0, ei - si)
        except Exception:
            pass
    has = 1.0 if (n_minor + n_major) > 0 else 0.0
    return float(n_minor), float(n_major), float(total_chars), has


def error_feats(df):
    """Average per-segment error stats across the two annotators (NaN-safe)."""
    a1 = df['errors_annotator1'].apply(parse_errors).tolist()
    a2 = df['errors_annotator2'].apply(parse_errors).tolist()
    feats = np.zeros((len(df), 4), dtype=np.float32)
    for i, (e1, e2) in enumerate(zip(a1, a2)):
        # average; if one is missing (all zeros + has=0 from missing string) just use both — already 0
        feats[i, 0] = (e1[0] + e2[0]) / 2.0
        feats[i, 1] = (e1[1] + e2[1]) / 2.0
        feats[i, 2] = (e1[2] + e2[2]) / 2.0
        feats[i, 3] = (e1[3] + e2[3]) / 2.0
    return feats


def main():
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    print(f'[device] {device}')
    print(f'[load] {CSV}')
    df = pd.read_csv(CSV, low_memory=False)
    df = df.dropna(subset=['src_text', 'sys_text', 'ref_text', 'score']).reset_index(drop=True)
    print(f'  rows: {len(df)}')

    # Build is_test mask via key match against batch_1000segs_merged.csv
    print(f'[load test] {TEST_CSV}')
    test_df = pd.read_csv(TEST_CSV, low_memory=False)
    test_keys = set(zip(
        test_df['doc_id'].astype(str),
        test_df['system'].astype(str),
        test_df['sys_text'].astype(str),
    ))
    keys = list(zip(
        df['doc_id'].astype(str),
        df['system'].astype(str),
        df['sys_text'].astype(str),
    ))
    is_test = np.array([k in test_keys for k in keys], dtype=bool)
    print(f'  is_test: {is_test.sum()}  is_train: {(~is_test).sum()}')

    # Metrics
    metrics = df[FEATURES].copy().fillna(df[FEATURES].mean()).values.astype(np.float32)
    scores = df['score'].values.astype(np.float32)

    src_list = df['src_text'].astype(str).tolist()
    tgt_list = df['sys_text'].astype(str).tolist()
    ref_list = df['ref_text'].astype(str).tolist()

    # Lengths (chars)
    src_len = np.array([len(s) for s in src_list], dtype=np.float32)
    tgt_len = np.array([len(t) for t in tgt_list], dtype=np.float32)
    ref_len = np.array([len(r) for r in ref_list], dtype=np.float32)
    ratio_ts = (tgt_len + 1) / (src_len + 1)
    ratio_tr = (tgt_len + 1) / (ref_len + 1)
    ratio_sr = (src_len + 1) / (ref_len + 1)
    len_feats = np.stack(
        [src_len, tgt_len, ref_len, ratio_ts, ratio_tr, ratio_sr], axis=1
    ).astype(np.float32)

    # Lang pair one-hot
    pair = (df['src_lang'].astype(str) + '-' + df['tgt_lang'].astype(str)).values
    uniq_lp = sorted(set(pair))
    lp_to_i = {p: i for i, p in enumerate(uniq_lp)}
    lp_onehot = np.zeros((len(pair), len(uniq_lp)), dtype=np.float32)
    for i, p in enumerate(pair):
        lp_onehot[i, lp_to_i[p]] = 1.0
    print(f'  lang pairs: {uniq_lp}')

    # Domain one-hot
    dom = df['domain'].astype(str).fillna('unknown').values
    uniq_dom = sorted(set(dom))
    dom_to_i = {d: i for i, d in enumerate(uniq_dom)}
    dom_onehot = np.zeros((len(dom), len(uniq_dom)), dtype=np.float32)
    for i, d in enumerate(dom):
        dom_onehot[i, dom_to_i[d]] = 1.0
    print(f'  domains: {uniq_dom}')

    # Error count features
    err_feats = error_feats(df)
    print(f'  err_feats shape: {err_feats.shape}, mean: {err_feats.mean(0)}')

    # Sentence embeddings (MiniLM, fast) for src / tgt / ref
    print(f'[sep encode] {SEP_MODEL}')
    sep_model = SentenceTransformer(SEP_MODEL, device=device)
    sep_model.max_seq_length = 128
    src_sep = sep_model.encode(src_list, batch_size=BATCH_SEP, show_progress_bar=True,
                               convert_to_numpy=True, normalize_embeddings=True).astype(np.float32)
    tgt_sep = sep_model.encode(tgt_list, batch_size=BATCH_SEP, show_progress_bar=True,
                               convert_to_numpy=True, normalize_embeddings=True).astype(np.float32)
    ref_sep = sep_model.encode(ref_list, batch_size=BATCH_SEP, show_progress_bar=True,
                               convert_to_numpy=True, normalize_embeddings=True).astype(np.float32)

    cos_st = (src_sep * tgt_sep).sum(1, keepdims=True).astype(np.float32)
    cos_rt = (ref_sep * tgt_sep).sum(1, keepdims=True).astype(np.float32)
    cos_sr = (src_sep * ref_sep).sum(1, keepdims=True).astype(np.float32)
    cos_all = np.concatenate([cos_st, cos_rt, cos_sr], axis=1)

    # Cross-encoded pair embedding (mpnet)
    pair_emb = encode_pairs(src_list, tgt_list, device)
    pair_emb = pair_emb / (np.linalg.norm(pair_emb, axis=1, keepdims=True) + 1e-9)

    print(f'[save] {OUT_NPZ}')
    np.savez_compressed(
        OUT_NPZ,
        pair_emb=pair_emb,
        src_sep=src_sep,
        tgt_sep=tgt_sep,
        ref_sep=ref_sep,
        cos_all=cos_all,
        len_feats=len_feats,
        lp_onehot=lp_onehot,
        dom_onehot=dom_onehot,
        err_feats=err_feats,
        metrics=metrics,
        scores=scores,
        is_test=is_test,
        lang_pairs=np.array(uniq_lp),
        domains=np.array(uniq_dom),
    )
    df[['doc_id', 'src_lang', 'tgt_lang', 'domain', 'system']].to_csv(OUT_IDX, index=False)
    print(f'[done] pair {pair_emb.shape}  src/tgt/ref sep {src_sep.shape}  '
          f'metrics {metrics.shape}  err {err_feats.shape}  is_test {is_test.sum()}')


if __name__ == '__main__':
    main()
