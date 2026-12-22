#!/usr/bin/env python3
"""Build all deliverables for Project 05: run model, plots, notebook, report."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor

ROOT = Path(__file__).parent
DATA = ROOT / "data"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

cols = (["unit", "cycle", "os1", "os2", "os3"] + [f"s{i}" for i in range(1, 22)])
tr = pd.read_csv(DATA / "train_FD001.txt", sep=r"\s+", header=None, names=cols)
te = pd.read_csv(DATA / "test_FD001.txt", sep=r"\s+", header=None, names=cols)
true = pd.read_csv(DATA / "RUL_FD001.txt", header=None)[0].values

assert tr.unit.nunique() == 100 and te.unit.nunique() == 100 and len(true) == 100, \
    f"engines train={tr.unit.nunique()} test={te.unit.nunique()} rul={len(true)}"

tr["RUL"] = (tr.groupby("unit").cycle.transform("max") - tr.cycle).clip(upper=125)
S = [c for c in cols[5:] if tr[c].std() > 1e-3]
rf = RandomForestRegressor(300, min_samples_leaf=5, random_state=0)
rf.fit(tr[S], tr.RUL)
pred = rf.predict(te.groupby("unit").last()[S])

rmse = float(np.sqrt(np.mean((pred - true) ** 2)))
mae = float(np.mean(np.abs(pred - true)))
within20 = float(np.mean(np.abs(pred - true) <= 20) * 100)
naive_val = float(tr.RUL.mean())
naive_rmse = float(np.sqrt(np.mean((naive_val - true) ** 2)))
print(f"RMSE={rmse:.2f} MAE={mae:.2f} within20={within20:.1f}% naive_RMSE={naive_rmse:.2f} naive_guess={naive_val:.1f}")
print(f"Sensors ({len(S)}): {S}")
print(f"Train rows={len(tr)} Test rows={len(te)}")
print(f"Train life: min={tr.groupby('unit').cycle.max().min()} max={tr.groupby('unit').cycle.max().max()} mean={tr.groupby('unit').cycle.max().mean():.1f}")
print(f"True test RUL: min={true.min()} max={true.max()} mean={true.mean():.1f}")

metrics = {"rmse": rmse, "mae": mae, "within20_pct": within20,
           "naive_rmse": naive_rmse, "naive_guess": naive_val,
           "sensors": S, "n_sensors": len(S),
           "train_rows": int(len(tr)), "test_rows": int(len(te))}
(ROOT / "metrics.json").write_text(json.dumps(metrics, indent=2))

out = pd.DataFrame({"unit": np.arange(1, 101), "true_RUL": true,
                    "pred_RUL": np.round(pred, 1), "error": np.round(pred - true, 1),
                    "abs_error": np.round(np.abs(pred - true), 1)})
out.to_csv(ROOT / "predictions.csv", index=False)

# --- Plot 1: sensor drift (s4) ---
tr2 = tr.copy()
tr2["cbf"] = tr2.cycle - tr2.groupby("unit").cycle.transform("max")  # -max..0
fig, ax = plt.subplots(figsize=(7, 4))
for _, g in tr2.groupby("unit"):
    ax.plot(g.cbf, g.s4, color="0.75", lw=0.5, alpha=0.5)
med = tr2.groupby("cbf").s4.median()
ax.plot(med.index, med.values, color="#E65100", lw=2, label="median of 100 engines")
ax.set_xlim(-320, 0)
ax.set_xlabel("cycles before failure"); ax.set_ylabel("sensor 4 (temperature)")
ax.set_title("A sensor drifts before failure — sensor 4, all 100 train engines")
ax.legend(frameon=False); fig.tight_layout()
fig.savefig(FIG / "sensor_drift.png", dpi=200); plt.close(fig)

# --- Plot 2: prediction vs truth, sorted, band +-20 ---
order = np.argsort(true)
t_s, p_s = true[order], pred[order]
x = np.arange(100)
fig, ax = plt.subplots(figsize=(7, 4))
ax.fill_between(x, t_s - 20, t_s + 20, color="#FBE9E7", label="±20 cycles band")
ax.plot(x, t_s, color="black", lw=2, label="true cycles left")
ax.scatter(x, p_s, s=18, color="#E65100", label="model", zorder=3)
ax.set_xlabel("100 unseen engines (sorted by true RUL)"); ax.set_ylabel("cycles left")
ax.set_title(f"Prediction vs truth — RMSE {rmse:.1f} cycles, {within20:.0f}% within ±20")
ax.legend(frameon=False); fig.tight_layout()
fig.savefig(FIG / "prediction_vs_truth.png", dpi=200); plt.close(fig)

# --- Plot 3: feature importance ---
imp = pd.Series(rf.feature_importances_, index=S).sort_values()
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.barh(imp.index, imp.values, color="#1B2A4A")
ax.set_xlabel("Random Forest importance"); ax.set_title("Which sensors matter most?")
fig.tight_layout(); fig.savefig(FIG / "feature_importance.png", dpi=200); plt.close(fig)

# --- Plot 4: residuals ---
fig, ax = plt.subplots(figsize=(7, 4))
ax.hist(pred - true, bins=20, color="#1B2A4A", edgecolor="white")
ax.axvline(0, color="#E65100", lw=2)
ax.set_xlabel("error = predicted − true (cycles)"); ax.set_ylabel("engines")
ax.set_title("Error distribution — most guesses are close, a few are far")
fig.tight_layout(); fig.savefig(FIG / "residuals.png", dpi=200); plt.close(fig)

print("Plots saved to figures/")
print(out.head(10).to_string(index=False))
print("Worst 5:")
print(out.reindex(out.abs_error.sort_values(ascending=False).index).head(5).to_string(index=False))
