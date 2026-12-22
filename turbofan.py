"""
Project 05 — Predict Failure Before the Engine Dies
NASA C-MAPSS Turbofan FD001 · Remaining Useful Life (RUL) · Random Forest

100 train engines run to failure. 100 test engines stop early.
Task: from the newest sensor reading of each test engine, guess how many
cycles it has left. Score = RMSE in cycles (lower is better).

Run:  python turbofan.py
Needs: data/train_FD001.txt, data/test_FD001.txt, data/RUL_FD001.txt
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

# 26 columns: unit, cycle, 3 operating settings, 21 sensors (s1..s21)
cols = (["unit", "cycle", "os1", "os2", "os3"]
        + [f"s{i}" for i in range(1, 22)])

tr = pd.read_csv("data/train_FD001.txt", sep=r"\s+", header=None, names=cols)
te = pd.read_csv("data/test_FD001.txt", sep=r"\s+", header=None, names=cols)
true = pd.read_csv("data/RUL_FD001.txt", header=None)[0].values  # 100 true RULs

# --- The 10-line core from the poster ---
tr["RUL"] = (tr.groupby("unit").cycle.transform("max") - tr.cycle).clip(upper=125)
S = [c for c in cols[5:] if tr[c].std() > 1e-3]          # 14 useful sensors
rf = RandomForestRegressor(300, min_samples_leaf=5, random_state=0)
rf.fit(tr[S], tr.RUL)
pred = rf.predict(te.groupby("unit").last()[S])          # newest reading
rmse = np.sqrt(np.mean((pred - true) ** 2))
print("RMSE", rmse)

# --- Extra honest checks (same run, no new tuning) ---
within20 = np.mean(np.abs(pred - true) <= 20) * 100
naive = np.full_like(true, tr.RUL.mean(), dtype=float)   # always guess the average
naive_rmse = np.sqrt(np.mean((naive - true) ** 2))
mae = np.mean(np.abs(pred - true))
print(f"MAE {mae:.2f} cycles")
print(f"Within +/-20 cycles: {within20:.1f}%")
print(f"Naive (always guess {tr.RUL.mean():.1f}) RMSE: {naive_rmse:.2f}")
print(f"Sensors used ({len(S)}): {S}")
print(f"Train rows {len(tr)} ({tr.unit.nunique()} engines) · "
      f"Test rows {len(te)} ({te.unit.nunique()} engines)")

if __name__ == "__main__":
    # Save predictions for the report / notebook
    out = pd.DataFrame({"unit": np.arange(1, 101), "true_RUL": true,
                        "pred_RUL": np.round(pred, 1),
                        "error": np.round(pred - true, 1)})
    out.to_csv("predictions.csv", index=False)
    print("Saved predictions.csv")
