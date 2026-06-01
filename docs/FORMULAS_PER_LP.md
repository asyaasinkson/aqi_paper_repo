# AQI: per-language-pair linear formulas

Companion to [AQI_FORMULAS_EXTRACTED.md](AQI_FORMULAS_EXTRACTED.md). Each LP gets an independent fit (no shared coefficients) on the segments of that LP only — so coefficients here may differ in **sign** from the global Track-A models. This is expected: e.g. `bert_xxl_f1` correlates negatively with score residuals on cs→de but positively on en→et.

Source: [aqi_artifacts/formulas_per_lp/](aqi_artifacts/formulas_per_lp/) (12 JSONs: 4 LP × 3 regressors). Strings are copied verbatim from each JSON's `formula_string` field.

All formulas use the same shape as Track A:

```
AQI_residual = intercept + Σ coef_i · z(x_i) + LP_offset(lp)
```

with the same global `StandardScaler` and same LP offset table as the global Track-A models (see [AQI_FORMULAS_EXTRACTED.md §0–§2](AQI_FORMULAS_EXTRACTED.md)).

Per-LP intercepts (replace global `+70.0335`):

| LP | intercept |
|---|---|
| cs→de_DE | +79.1242 |
| en→cs_CZ | +76.8545 |
| en→et_EE | +54.7583 |
| en→ru_RU | +75.2850 |

---

## cs→de_DE  (n_test = 200)

**ridge** — ρ=0.514, MAE=10.51, RMSE=13.29
```
AQI_residual = +79.1242 -7.0530*z(bert_xxl_f1) +8.6598*z(chrf) +3.7808*z(cometkiwi_xxl) -4.3456*z(metricx_hybrid_xxl) +1.9174*z(ter) +3.9580*z(xcomet) + LP_offset(lp)
```

**lasso** — ρ=0.512, MAE=10.56, RMSE=13.34
```
AQI_residual = +79.1242 -7.6121*z(bert_xxl_f1) +9.3541*z(chrf) +3.8524*z(cometkiwi_xxl) -4.3671*z(metricx_hybrid_xxl) +2.1342*z(ter) +3.9929*z(xcomet) + LP_offset(lp)
```

**elasticnet** — ρ=0.514, MAE=10.52, RMSE=13.30
```
AQI_residual = +79.1242 -7.1343*z(bert_xxl_f1) +8.7806*z(chrf) +3.7935*z(cometkiwi_xxl) -4.3464*z(metricx_hybrid_xxl) +1.9564*z(ter) +3.9701*z(xcomet) + LP_offset(lp)
```

---

## en→cs_CZ  (n_test = 200)

**ridge** — ρ=0.434, MAE=9.63, RMSE=12.34
```
AQI_residual = +76.8545 +0.3431*z(bert_xxl_f1) +0.5800*z(chrf) +1.1570*z(cometkiwi_xxl) -3.9410*z(metricx_hybrid_xxl) -0.3416*z(ter) +1.0798*z(xcomet) + LP_offset(lp)
```

**lasso** — ρ=0.415, MAE=9.81, RMSE=12.39
```
AQI_residual = +76.8545 +0.0000*z(bert_xxl_f1) +0.2298*z(chrf) +0.9644*z(cometkiwi_xxl) -4.3852*z(metricx_hybrid_xxl) +0.0000*z(ter) +0.8050*z(xcomet) + LP_offset(lp)
```

**elasticnet** — ρ=0.426, MAE=9.70, RMSE=12.35
```
AQI_residual = +76.8545 +0.1858*z(bert_xxl_f1) +0.4338*z(chrf) +1.0880*z(cometkiwi_xxl) -4.0550*z(metricx_hybrid_xxl) -0.2239*z(ter) +1.0022*z(xcomet) + LP_offset(lp)
```

---

## en→et_EE  (n_test = 200)

**ridge** — ρ=0.566, MAE=17.20, RMSE=22.05
```
AQI_residual = +54.7583 +4.6591*z(bert_xxl_f1) +1.9890*z(chrf) +1.5490*z(cometkiwi_xxl) -4.1881*z(metricx_hybrid_xxl) -1.9584*z(ter) +2.9038*z(xcomet) + LP_offset(lp)
```

**lasso** — ρ=0.574, MAE=17.38, RMSE=22.33
```
AQI_residual = +54.7583 +7.1595*z(bert_xxl_f1) +0.0000*z(chrf) +1.3023*z(cometkiwi_xxl) -4.4226*z(metricx_hybrid_xxl) -0.9908*z(ter) +2.7858*z(xcomet) + LP_offset(lp)
```

**elasticnet** — ρ=0.566, MAE=17.24, RMSE=22.11
```
AQI_residual = +54.7583 +4.9832*z(bert_xxl_f1) +1.7614*z(chrf) +1.4939*z(cometkiwi_xxl) -4.1714*z(metricx_hybrid_xxl) -1.8730*z(ter) +2.8736*z(xcomet) + LP_offset(lp)
```

---

## en→ru_RU  (n_test = 300)

**ridge** — ρ=0.352, MAE=13.89, RMSE=17.69
```
AQI_residual = +75.2850 +1.1712*z(bert_xxl_f1) -2.5360*z(chrf) +0.0929*z(cometkiwi_xxl) -3.9242*z(metricx_hybrid_xxl) -4.0329*z(ter) +3.8919*z(xcomet) + LP_offset(lp)
```

**lasso** — ρ=0.359, MAE=13.86, RMSE=17.54  *(L1 zeroed bert and cometkiwi)*
```
AQI_residual = +75.2850 +0.0000*z(bert_xxl_f1) -2.8921*z(chrf) +0.0000*z(cometkiwi_xxl) -4.0148*z(metricx_hybrid_xxl) -4.1165*z(ter) +3.9346*z(xcomet) + LP_offset(lp)
```

**elasticnet** — ρ=0.357, MAE=13.87, RMSE=17.65  *(L1 zeroed cometkiwi)*
```
AQI_residual = +75.2850 +0.8918*z(bert_xxl_f1) -1.9276*z(chrf) +0.0000*z(cometkiwi_xxl) -3.8569*z(metricx_hybrid_xxl) -3.4646*z(ter) +3.8753*z(xcomet) + LP_offset(lp)
```
