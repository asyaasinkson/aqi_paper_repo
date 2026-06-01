"""Unified AQI closed-form formula trainer.

Tracks:
    A   vanilla — raw metrics, per-LP offset
    B1  transforms only — metric-specific transforms, per-LP offset, no synth
    B2  synth only — raw metrics + synth perturbation augmentation, per-LP offset
    B   full — transforms + synth + per-LP offset

Regressors: lasso, ridge, elasticnet (CV-tuned).

Outputs:
    aqi_artifacts/formulas/{track}_{regressor}.json
        - coefficients (median over bootstrap)
        - ci_low, ci_high (2.5/97.5 percentile)
        - intercept, lp_offsets, scaler params
        - test_metrics on held-out test set
        - stability stats (CI width, sign-flip rate, drop rate)
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import ElasticNetCV, LassoCV, RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
TRAIN_CSV = ROOT / "data" / "wmt25-all-segments-unified.csv"
TEST_CSV = ROOT / "data" / "batch_1000segs_merged.csv"
CALIB_JSON = ROOT / "analysis" / "aqi_v2_calibration.json"
SYNTH_SCORED = ROOT / "aqi_artifacts" / "synth_to_score" / "synth_perturbations_scored.csv"
OUT_DIR = ROOT / "aqi_artifacts" / "formulas"

FEATURES_FULL = ["bert_xxl_f1", "chrf", "cometkiwi_xxl", "metricx_hybrid_xxl", "ter", "xcomet"]
FEATURES_4FEAT = ["cometkiwi_xxl", "metricx_hybrid_xxl", "ter", "xcomet"]
FEATURES = FEATURES_FULL  # mutated in main() based on --features-subset
TARGET = "score"


def lp_safe(lp: str) -> str:
    return lp.replace("->", "_to_").replace("_", "-")


def load_lp_offsets() -> dict:
    with open(CALIB_JSON) as f:
        d = json.load(f)
    return d.get("lp_offsets_f1_core", {})


def lp_key(row) -> str:
    return f"{row['src_lang']}->{row['tgt_lang']}"


def apply_transforms(df: pd.DataFrame) -> pd.DataFrame:
    """Metric-specific transforms (Track B1/B). All map to roughly [0,1] quality.
    Skips any column not present in df (e.g., when --features-subset 4feat)."""
    out = df.copy()
    # BERTScore baseline rescale: assume baseline ~0.85 typical for BERT-large multilingual
    if "bert_xxl_f1" in out.columns:
        b = 0.85
        out["bert_xxl_f1"] = (out["bert_xxl_f1"].clip(b, 1.0) - b) / (1.0 - b)
    # xCOMET, COMETKiwi already [0,1]-ish (but may sometimes be on [0,100] depending on pipeline)
    for col in ("xcomet", "cometkiwi_xxl"):
        if col in out.columns:
            s = out[col]
            if s.dropna().max() > 1.5:  # detect 0-100 scale
                s = s / 100.0
            out[col] = s.clip(0.0, 1.0)
    # MetricX: raw is [0,25] error → flip + normalize → quality [0,1]
    if "metricx_hybrid_xxl" in out.columns:
        mx = out["metricx_hybrid_xxl"].clip(0.0, 25.0)
        out["metricx_hybrid_xxl"] = (25.0 - mx) / 25.0
    # chrF: [0,100] → [0,1]
    if "chrf" in out.columns:
        cf = out["chrf"]
        if cf.dropna().max() > 1.5:
            cf = cf / 100.0
        out["chrf"] = cf.clip(0.0, 1.0)
    # TER: error in [0,∞), flip to quality [0,1]
    if "ter" in out.columns:
        ter = out["ter"]
        if ter.dropna().max() > 1.5:
            ter = ter / 100.0
        out["ter"] = (1.0 - ter).clip(0.0, 1.0)
    return out


def load_train(track: str) -> pd.DataFrame:
    df = pd.read_csv(TRAIN_CSV)
    df = df.dropna(subset=FEATURES + [TARGET]).copy()
    df["lp"] = df.apply(lp_key, axis=1)

    if track in ("B2", "B"):
        if not SYNTH_SCORED.exists():
            raise FileNotFoundError(
                f"Track {track} requires scored synth at {SYNTH_SCORED}. "
                f"Run aqi_synth_perturbations.py and have user score it first."
            )
        synth = pd.read_csv(SYNTH_SCORED)
        synth = synth.dropna(subset=FEATURES + ["expected_score"]).copy()
        synth = synth.rename(columns={"expected_score": TARGET})
        if "lp" not in synth.columns:
            synth["lp"] = synth["src_lang"].astype(str) + "->" + synth["tgt_lang"].astype(str)
        df = pd.concat([df[FEATURES + [TARGET, "lp"]], synth[FEATURES + [TARGET, "lp"]]], ignore_index=True)
        print(f"[load] augmented with {len(synth)} synth rows")

    if track in ("B1", "B"):
        df_t = df[FEATURES].copy()
        df_t["lp"] = df["lp"].values
        df_t[TARGET] = df[TARGET].values
        df_t[FEATURES] = apply_transforms(df_t)[FEATURES]
        df = df_t

    return df[FEATURES + [TARGET, "lp"]].reset_index(drop=True)


def load_test(track: str) -> pd.DataFrame:
    df = pd.read_csv(TEST_CSV)
    df = df.dropna(subset=FEATURES + [TARGET]).copy()
    df["lp"] = df.apply(lp_key, axis=1)
    if track in ("B1", "B"):
        df_t = df[FEATURES].copy()
        df_t["lp"] = df["lp"].values
        df_t[TARGET] = df[TARGET].values
        # carry per-annotator + sys_text columns for downstream report if needed
        for c in ("score_annotator1", "score_annotator2", "errors_annotator1", "errors_annotator2"):
            if c in df.columns:
                df_t[c] = df[c].values
        df_t[FEATURES] = apply_transforms(df_t)[FEATURES]
        df = df_t
    return df.reset_index(drop=True)


def make_regressor(name: str):
    if name == "lasso":
        return LassoCV(cv=5, random_state=0, n_alphas=50, max_iter=20000)
    if name == "ridge":
        return RidgeCV(alphas=np.logspace(-3, 3, 50), cv=5)
    if name == "elasticnet":
        return ElasticNetCV(
            cv=5, random_state=0, n_alphas=50, max_iter=20000, l1_ratio=[0.1, 0.5, 0.9]
        )
    raise ValueError(name)


def fit_with_lp_offset(X: np.ndarray, y: np.ndarray, lp_arr: np.ndarray, lp_offsets: dict, regressor_name: str):
    """Subtract LP offset from y, fit on residual."""
    offsets = np.array([lp_offsets.get(lp, 0.0) for lp in lp_arr])
    y_adj = y - offsets
    scaler = StandardScaler().fit(X)
    Xs = scaler.transform(X)
    model = make_regressor(regressor_name).fit(Xs, y_adj)
    return model, scaler


def predict_with_offset(model, scaler, X: np.ndarray, lp_arr: np.ndarray, lp_offsets: dict) -> np.ndarray:
    Xs = scaler.transform(X)
    pred = model.predict(Xs)
    offsets = np.array([lp_offsets.get(lp, 0.0) for lp in lp_arr])
    return pred + offsets


def bootstrap_coefs(X: np.ndarray, y: np.ndarray, lp_arr: np.ndarray, lp_offsets: dict, regressor_name: str, n_boot: int, seed: int):
    rng = np.random.default_rng(seed)
    n = len(y)
    coefs = np.zeros((n_boot, X.shape[1]))
    intercepts = np.zeros(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        model, scaler = fit_with_lp_offset(X[idx], y[idx], lp_arr[idx], lp_offsets, regressor_name)
        # transform coefs back to standardized space (already standardized in fit)
        coefs[b] = model.coef_
        intercepts[b] = model.intercept_
    return coefs, intercepts


def evaluate(pred: np.ndarray, y: np.ndarray, errors_anno=None) -> dict:
    rho, _ = spearmanr(pred, y)
    mae = mean_absolute_error(y, pred)
    rmse = float(np.sqrt(mean_squared_error(y, pred)))
    # tier agreement: Good>=85, Med 60-84, Bad<60
    def tier(arr):
        return np.where(arr >= 85, 2, np.where(arr >= 60, 1, 0))
    tier_agree = float(np.mean(tier(pred) == tier(y)))
    out = {"spearman": float(rho), "mae": float(mae), "rmse": rmse, "tier_agreement": tier_agree, "n": int(len(y))}
    # major-error AUC if anno errors provided
    if errors_anno is not None:
        try:
            has_major = errors_anno.apply(_has_major).astype(int).values
            if has_major.sum() >= 5 and (len(has_major) - has_major.sum()) >= 5:
                # invert pred direction since lower AQI = more errors
                out["major_auc"] = float(roc_auc_score(has_major, -pred))
        except Exception:
            pass
    return out


def _has_major(cell) -> bool:
    if pd.isna(cell):
        return False
    s = str(cell)
    return ("major" in s.lower()) or ("critical" in s.lower())


def main() -> None:
    global FEATURES
    p = argparse.ArgumentParser()
    p.add_argument("--track", choices=["A", "B1", "B2", "B"], required=True)
    p.add_argument("--regressor", choices=["lasso", "ridge", "elasticnet"], required=True)
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lp", type=str, default=None,
                   help="If set, train+test on single LP only (e.g., 'cs->de_DE'). "
                        "Disables per-LP offset (single-LP fit).")
    p.add_argument("--features-subset", choices=["full", "4feat"], default="full",
                   help="full = 6 features; 4feat = drop bert_xxl_f1 + chrf")
    args = p.parse_args()

    # Pick feature set
    if args.features_subset == "4feat":
        FEATURES = FEATURES_4FEAT[:]
    else:
        FEATURES = FEATURES_FULL[:]

    # Output dir + filename
    if args.lp is not None:
        out_dir = ROOT / "aqi_artifacts" / "formulas_per_lp"
        suffix = ""
    else:
        out_dir = OUT_DIR
        suffix = "_4feat" if args.features_subset == "4feat" else ""
    out_dir.mkdir(parents=True, exist_ok=True)

    lp_offsets_full = load_lp_offsets()
    # If single-LP mode → disable offset (set all to 0)
    if args.lp is not None:
        lp_offsets = {args.lp: 0.0}
    else:
        lp_offsets = lp_offsets_full

    print(f"[run] track={args.track} regressor={args.regressor} n_boot={args.n_boot} "
          f"features={FEATURES} lp={args.lp}")
    print(f"[run] lp_offsets = {lp_offsets}")

    train = load_train(args.track)
    test = load_test(args.track)

    if args.lp is not None:
        train = train[train["lp"] == args.lp].reset_index(drop=True)
        test = test[test["lp"] == args.lp].reset_index(drop=True)
        print(f"[lp] filtered → train n={len(train)} test n={len(test)}")
        if len(train) < 30 or len(test) < 10:
            raise ValueError(f"Too few samples for LP {args.lp}: train={len(train)} test={len(test)}")

    X = train[FEATURES].to_numpy(dtype=float)
    y = train[TARGET].to_numpy(dtype=float)
    lp_arr = train["lp"].to_numpy()

    # Single full fit for the headline model
    model, scaler = fit_with_lp_offset(X, y, lp_arr, lp_offsets, args.regressor)
    final_coefs = model.coef_.copy()
    final_intercept = float(model.intercept_)

    # Bootstrap
    print(f"[boot] running {args.n_boot} bootstrap resamples ...")
    coefs, intercepts = bootstrap_coefs(X, y, lp_arr, lp_offsets, args.regressor, args.n_boot, args.seed)
    median = np.median(coefs, axis=0)
    ci_low = np.percentile(coefs, 2.5, axis=0)
    ci_high = np.percentile(coefs, 97.5, axis=0)
    ci_width = ci_high - ci_low
    sign_flip = np.mean(np.sign(coefs) != np.sign(median[None, :]), axis=0)
    drop_rate = np.mean(coefs == 0.0, axis=0)

    # Test prediction with median-coef formula (use scaler from full fit)
    Xt = test[FEATURES].to_numpy(dtype=float)
    Xt_s = scaler.transform(Xt)
    pred_test = Xt_s @ median + np.median(intercepts)
    pred_test = pred_test + np.array([lp_offsets.get(lp, 0.0) for lp in test["lp"].to_numpy()])
    pred_test = np.clip(pred_test, 0.0, 100.0)

    yt = test[TARGET].to_numpy(dtype=float)
    test_metrics = evaluate(pred_test, yt, errors_anno=test.get("errors_annotator1"))

    # Per-LP test metrics
    per_lp = {}
    for lp, sub in test.groupby("lp"):
        idx = sub.index.to_numpy()
        per_lp[lp] = evaluate(pred_test[idx], yt[idx])

    # Build human-readable formula string (transformed feature space)
    terms = []
    for f, c in zip(FEATURES, median):
        terms.append(f"{c:+.4f}*z({f})")
    formula_str = "AQI_residual = " + f"{np.median(intercepts):+.4f} " + " ".join(terms) + "  +  LP_offset(lp)"

    # Detect synthetic-priors caveat: scored synth file has cheap-imputed metrics
    synth_metrics_synthetic = False
    if args.track in ("B2", "B") and SYNTH_SCORED.exists():
        try:
            head = pd.read_csv(SYNTH_SCORED, nrows=1)
            if "_synth_imputed" in head.columns:
                synth_metrics_synthetic = True
        except Exception:
            pass

    payload = {
        "track": args.track,
        "regressor": args.regressor,
        "features": FEATURES,
        "features_subset": args.features_subset,
        "single_lp": args.lp,
        "transforms_applied": args.track in ("B1", "B"),
        "synth_augmented": args.track in ("B2", "B"),
        "synth_metrics_synthetic": synth_metrics_synthetic,
        "lp_offsets": lp_offsets,
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "intercept_full_fit": final_intercept,
        "intercept_boot_median": float(np.median(intercepts)),
        "intercept_ci_low": float(np.percentile(intercepts, 2.5)),
        "intercept_ci_high": float(np.percentile(intercepts, 97.5)),
        "coefficients_full_fit": dict(zip(FEATURES, final_coefs.tolist())),
        "coefficients": dict(zip(FEATURES, median.tolist())),
        "ci_low": dict(zip(FEATURES, ci_low.tolist())),
        "ci_high": dict(zip(FEATURES, ci_high.tolist())),
        "ci_width": dict(zip(FEATURES, ci_width.tolist())),
        "sign_flip_rate": dict(zip(FEATURES, sign_flip.tolist())),
        "drop_rate": dict(zip(FEATURES, drop_rate.tolist())),
        "test_metrics": test_metrics,
        "test_metrics_per_lp": per_lp,
        "formula_string": formula_str,
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "n_boot": args.n_boot,
    }

    if args.lp is not None:
        out = out_dir / f"{lp_safe(args.lp)}_{args.track}_{args.regressor}.json"
    else:
        out = out_dir / f"{args.track}_{args.regressor}{suffix}.json"
    out.write_text(json.dumps(payload, indent=2))
    print(f"[out] wrote {out}")
    print(f"[out] test ρ={test_metrics['spearman']:.3f} MAE={test_metrics['mae']:.2f} tier={test_metrics['tier_agreement']:.3f}")
    print(f"[out] formula: {formula_str}")


if __name__ == "__main__":
    main()
