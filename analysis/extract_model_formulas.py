#!/usr/bin/env python3
"""Extract AQI formulas from sklearn pickles in aqi_artifacts/models/.

For each model:
  - Linear (Ridge, LogisticRegression): exact formula via coef_ / intercept_ / scaler.
  - MLP: exact multi-layer formula via coefs_ / intercepts_ / activation.
  - Tree ensembles (RF, HistGB, LightGBM, XGBoost) and KNN: surrogate Ridge fit on
    model predictions, yielding linear approximation + R^2 vs original predictions.

Writes aqi_artifacts/extracted_formulas.json (machine-readable dump).
"""

import json
import os
import pickle

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.linear_model import Ridge as SurrogateRidge
from sklearn.metrics import r2_score
from sklearn.neural_network import MLPRegressor, MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..'))
CSV = os.path.join(ROOT, 'data', 'wmt25-all-segments-unified.csv')
MODELS_DIR = os.path.join(ROOT, 'aqi_artifacts', 'models')
OUT_JSON = os.path.join(ROOT, 'aqi_artifacts', 'extracted_formulas.json')
EXTRA_PKL = os.path.join(ROOT, 'aqi_artifacts', 'random_forest_aqi_model.pkl')

FEATURES = ['bert_xxl_f1', 'chrf', 'cometkiwi_xxl',
            'metricx_hybrid_xxl', 'ter', 'xcomet']


def load_train_X():
    df = pd.read_csv(CSV, low_memory=False)
    return df[FEATURES].fillna(df[FEATURES].mean()).values


def split_pipeline(model):
    """Return (scaler_or_None, final_estimator)."""
    if isinstance(model, Pipeline):
        scaler = None
        for name, step in model.named_steps.items():
            if isinstance(step, StandardScaler):
                scaler = step
        final = model.steps[-1][1]
        return scaler, final
    return None, model


def linear_formula(coef, intercept, scaler, feat_names):
    """Return formula string + structured weights.

    Linear pipeline applies StandardScaler then linear: y = sum(coef_i * z_i) + b.
    With z_i = (x_i - mu_i) / sigma_i.
    """
    coef = np.asarray(coef).ravel()
    intercept = float(np.asarray(intercept).ravel()[0])
    out = {
        'kind': 'linear_exact',
        'intercept': intercept,
        'coefficients_z': {f: float(coef[i]) for i, f in enumerate(feat_names)},
    }
    if scaler is not None:
        out['scaler_mean'] = {f: float(scaler.mean_[i]) for i, f in enumerate(feat_names)}
        out['scaler_scale'] = {f: float(scaler.scale_[i]) for i, f in enumerate(feat_names)}
        # Also expose the equivalent "raw" formula y = b' + sum(c'_i * x_i)
        raw_coef = coef / scaler.scale_
        raw_intercept = intercept - float(np.dot(coef, scaler.mean_ / scaler.scale_))
        out['intercept_raw'] = raw_intercept
        out['coefficients_raw'] = {f: float(raw_coef[i]) for i, f in enumerate(feat_names)}
    parts = [f"{intercept:+.4f}"]
    for i, f in enumerate(feat_names):
        if scaler is not None:
            parts.append(f"{coef[i]:+.4f}*z({f})")
        else:
            parts.append(f"{coef[i]:+.4f}*{f}")
    out['formula_string'] = "y = " + " ".join(parts)
    return out


def mlp_formula(mlp, scaler, feat_names):
    coefs = [w.tolist() for w in mlp.coefs_]
    intercepts = [b.tolist() for b in mlp.intercepts_]
    return {
        'kind': 'mlp_exact',
        'activation_hidden': mlp.activation,           # e.g. 'relu'
        'activation_output': getattr(mlp, 'out_activation_', 'identity'),
        'hidden_layer_sizes': list(mlp.hidden_layer_sizes),
        'n_layers': mlp.n_layers_,
        'scaler_mean': {f: float(scaler.mean_[i]) for i, f in enumerate(feat_names)} if scaler else None,
        'scaler_scale': {f: float(scaler.scale_[i]) for i, f in enumerate(feat_names)} if scaler else None,
        'weights_per_layer': coefs,        # list of (in, out) matrices
        'biases_per_layer': intercepts,    # list of (out,) vectors
        'formula_template': (
            "z = (x - scaler_mean) / scaler_scale; "
            "h_1 = act_hidden(W_1 @ z + b_1); "
            "h_l = act_hidden(W_l @ h_{l-1} + b_l) for l=2..L-1; "
            "y = act_output(W_L @ h_{L-1} + b_L)"
        ),
    }


def surrogate_formula(model, label_encoder, target_kind, X_train, feat_names):
    """Fit Ridge(z(x)) on model predictions. Return linear-approx formula + R^2."""
    # Get continuous predictions to regress against
    if target_kind == 'reg':
        y_pred = model.predict(X_train).astype(float)
    elif target_kind == 'bin':
        y_pred = model.predict_proba(X_train)[:, 1]
    else:  # mclf — surrogate score = expected class index (probabilistic)
        proba = model.predict_proba(X_train)
        # Use class indices weighted by probability; if encoder available, keep encoded
        idx = np.arange(proba.shape[1])
        y_pred = proba @ idx
    scaler = StandardScaler().fit(X_train)
    Z = scaler.transform(X_train)
    surrogate = Ridge(alpha=1.0, random_state=42).fit(Z, y_pred)
    y_surrogate = surrogate.predict(Z)
    r2 = float(r2_score(y_pred, y_surrogate))
    out = linear_formula(surrogate.coef_, np.array([surrogate.intercept_]), scaler, feat_names)
    out['kind'] = 'surrogate_ridge'
    out['surrogate_R2'] = r2
    out['surrogate_target'] = (
        'model.predict' if target_kind == 'reg'
        else 'model.predict_proba[:,1]' if target_kind == 'bin'
        else 'expected class index from predict_proba'
    )
    return out


def extract_one(pkl_path, X_train):
    with open(pkl_path, 'rb') as f:
        payload = pickle.load(f)
    model = payload['model']
    target_kind = payload.get('target_kind', 'reg')
    label_encoder = payload.get('label_encoder')
    feat_names = payload.get('feature_names', FEATURES)

    scaler, final = split_pipeline(model)
    cls = type(final).__name__

    info = {
        'pickle': os.path.relpath(pkl_path, ROOT),
        'estimator_class': cls,
        'target_kind': target_kind,
        'feature_order': list(feat_names),
    }
    if label_encoder is not None:
        info['class_labels'] = label_encoder.classes_.tolist()

    if cls == 'Ridge':
        info.update(linear_formula(final.coef_, final.intercept_, scaler, feat_names))
    elif cls == 'LogisticRegression':
        # Binary: coef_ shape (1, n) → logit; multi: (k, n)
        if final.coef_.shape[0] == 1:
            f = linear_formula(final.coef_[0], final.intercept_[:1], scaler, feat_names)
            f['kind'] = 'logistic_exact'
            f['link'] = 'p = sigmoid(y)'
            f['formula_string'] = "logit = " + f['formula_string'].split('y = ')[1] + "; p = 1/(1+exp(-logit))"
            info.update(f)
        else:
            # multinomial — store per-class coefs
            info['kind'] = 'logistic_multinomial_exact'
            info['intercept_per_class'] = final.intercept_.tolist()
            info['coefficients_z_per_class'] = {
                str(label_encoder.classes_[k] if label_encoder else k):
                    {f: float(final.coef_[k, i]) for i, f in enumerate(feat_names)}
                for k in range(final.coef_.shape[0])
            }
            if scaler is not None:
                info['scaler_mean'] = {f: float(scaler.mean_[i]) for i, f in enumerate(feat_names)}
                info['scaler_scale'] = {f: float(scaler.scale_[i]) for i, f in enumerate(feat_names)}
            info['link'] = 'p_k = softmax(intercept_k + sum(coef_k_i * z_i))'
    elif cls in ('MLPRegressor', 'MLPClassifier'):
        info.update(mlp_formula(final, scaler, feat_names))
    else:
        info.update(surrogate_formula(model, label_encoder, target_kind, X_train, feat_names))

    return info


def main():
    X_train = load_train_X()
    print(f'[load] X_train shape={X_train.shape}')

    results = {}
    pkl_files = sorted(p for p in os.listdir(MODELS_DIR) if p.endswith('.pkl'))
    for fn in pkl_files:
        key = fn[:-4]
        path = os.path.join(MODELS_DIR, fn)
        try:
            results[key] = extract_one(path, X_train)
            kind = results[key].get('kind', '?')
            extra = ''
            if 'surrogate_R2' in results[key]:
                extra = f"  R²={results[key]['surrogate_R2']:.3f}"
            print(f'  ok  {key:<48} {kind}{extra}')
        except Exception as e:
            print(f'  FAIL {key}: {e}')
            results[key] = {'error': str(e)}

    # Standalone RF pickle (different payload format — bare model)
    if os.path.exists(EXTRA_PKL):
        try:
            with open(EXTRA_PKL, 'rb') as f:
                obj = pickle.load(f)
            model = obj['model'] if isinstance(obj, dict) and 'model' in obj else obj
            scaler, final = split_pipeline(model)
            cls = type(final).__name__
            info = {
                'pickle': os.path.relpath(EXTRA_PKL, ROOT),
                'estimator_class': cls,
                'target_kind': 'reg',
                'feature_order': FEATURES,
                'note': 'Standalone RF pickle. Same training data as A_score_reg__M2_RandomForest.',
            }
            info.update(surrogate_formula(model, None, 'reg', X_train, FEATURES))
            results['standalone_random_forest_aqi_model'] = info
            print(f"  ok  standalone_random_forest_aqi_model               surrogate  R²={info['surrogate_R2']:.3f}")
        except Exception as e:
            print(f'  FAIL standalone RF: {e}')

    with open(OUT_JSON, 'w') as f:
        json.dump(results, f, indent=2)
    print(f'\n✓ wrote {OUT_JSON}')


if __name__ == '__main__':
    main()
