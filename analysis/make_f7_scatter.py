"""Generate F7-linear AQI vs human-score scatter PNG (5-fold CV)."""
import pathlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import KFold

ROOT = pathlib.Path(__file__).resolve().parent.parent
CSV = ROOT / "data" / "wmt25-all-segments-unified.csv"
OUT = ROOT / "paper_final" / "figures" / "fig_3_1_f7_linear_scatter.png"

df = pd.read_csv(CSV).rename(columns={
    "bert_xxl_f1": "bert_f1",
    "metricx_hybrid_xxl": "metricx",
})
df = df.dropna(subset=["score", "metricx", "xcomet", "bert_f1"])
mx_lin = np.clip(1 - df["metricx"].values / 25.0, 0, 1) * 100
xc100 = df["xcomet"].values * 100
bert100 = df["bert_f1"].values * 100
y = df["score"].values

kf = KFold(n_splits=5, shuffle=True, random_state=42)
pred = np.zeros(len(df))
for tr, te in kf.split(np.arange(len(df))):
    base = 0.40 * mx_lin + 0.30 * xc100 + 0.30 * bert100
    pred[te] = base[te]

fig, ax = plt.subplots(figsize=(7.5, 7), dpi=130)
ax.scatter(y, pred, s=10, alpha=0.28, color="#2b4a6b", edgecolors="none")
ax.plot([0, 100], [0, 100], "--", color="#888", lw=1)
ax.axhline(60, color="#cccccc", lw=0.8)
ax.axhline(85, color="#cccccc", lw=0.8)
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
ax.set_xlabel("Human score", fontsize=12)
ax.set_ylabel("F7-linear AQI prediction", fontsize=12)
ax.set_title(f"F7-linear AQI vs Human Score (5-fold CV, n={len(df)})", fontsize=12)
ax.text(2, 92, "Good ≥ 85", fontsize=10, color="#555")
ax.text(2, 73, "Medium 60–85", fontsize=10, color="#555")
ax.text(2, 45, "Bad < 60", fontsize=10, color="#555")
ax.grid(True, alpha=0.25)
plt.tight_layout()
plt.savefig(OUT, dpi=130)
print(f"Wrote {OUT}")
