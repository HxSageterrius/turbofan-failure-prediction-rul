# Predict Failure Before the Engine Dies ✈️

**Jet-engine Remaining Useful Life (RUL) prediction with every standard ML method — regression, classification, and unsupervised learning — on NASA's C-MAPSS turbofan data.**

![Python](https://img.shields.io/badge/Python-3.12-blue) ![scikit-learn](https://img.shields.io/badge/scikit--learn-1.10-orange) ![Dataset](https://img.shields.io/badge/Dataset-NASA%20C--MAPSS%20FD001-green)

> 🚀 **Live demo:** [hxsageterrius.github.io/turbofan-failure-prediction-rul](https://hxsageterrius.github.io/turbofan-failure-prediction-rul/) — interactive frontend, every chart from the real model results.
>
> 100 jet engines run until they break. 100 more stop early. Guess how many cycles each one has left.
> Predictive maintenance is where ML saves real money: fix the engine *before* it fails, not after.

## 🏆 Headline results (100 unseen test engines)

| Task | Best model | Score |
|---|---|---|
| **Regression** — cycles left | **Bagging** | **RMSE 17.98 cycles**, MAE 12.84, 76% within ±20 |
| Regression baseline (v1) | Random Forest | RMSE 18.26, 75% within ±20 |
| Naive baseline | Always guess 86.8 | RMSE 43.07 |
| **Classification** — fail within 30 cycles? | **Naive Bayes** | **F1 0.885**, Recall 0.92, ROC-AUC 0.988 |
| **3 health states** | **MLP** | Accuracy 0.89, macro-F1 0.833 |
| **Unsupervised** | PCA + K-Means | 79.2% variance in 2 PCs; label-free near-failure cluster found |

![All regression methods](figures/regression_comparison.png)

## The problem

Each engine is watched by 21 sensors every cycle (one take-off/landing cycle). Training engines run **to failure**, so we know the exact death cycle. Test engines stop **before** failure — from only their **newest sensor reading**, predict the **Remaining Useful Life (RUL)**.

- **Train:** 100 engines, 20,631 cycles, life 128–362 cycles
- **Test:** 100 unseen engines, 13,096 cycles, true RUL 7–145 cycles
- **FD001:** one operating condition (sea level), one fault mode (high-pressure compressor degradation)
- 6 sensors never move + 1 near-constant → **14 useful sensors**

![A sensor drifts before failure](figures/sensor_drift.png)

Sensor 4 (temperature) sits flat around 1400 for most of life, then climbs in roughly the last 100 cycles. The engine drifts before it dies — that drift is the signal.

## Regression — all 14 methods

Target: `RUL = max_cycle − current_cycle`, clipped at 125 (healthy sensors are flat early on; "125+ = still healthy"). One prediction per test engine, from its last reading.

| Rank | Model | RMSE | MAE | R² | Within ±20 |
|---|---|---|---|---|---|
| 1 | **Bagging** | **17.98** | **12.84** | 0.813 | **76%** |
| 2 | MLP (Neural Net) | 17.98 | 13.19 | 0.813 | 74% |
| 3 | Extra Trees | 17.98 | 13.14 | 0.813 | 74% |
| 4 | Random Forest | 18.26 | 13.23 | 0.807 | 75% |
| 5 | Stacking Ensemble | 18.49 | 13.24 | 0.802 | 73% |
| 6 | Gradient Boosting (Hist) | 18.72 | 13.42 | 0.797 | 75% |
| 7 | KNN Regressor | 18.79 | 13.62 | 0.796 | 75% |
| 8 | SVR (RBF) | 19.49 | 14.19 | 0.780 | 75% |
| 9 | Decision Tree | 21.01 | 15.65 | 0.744 | 71% |
| 10 | Linear / Ridge / ElasticNet | 21.90 | 17.61 | 0.722 | 65% |
| 11 | Lasso | 21.94 | 17.65 | 0.721 | 65% |
| 12 | AdaBoost | 22.72 | 18.50 | 0.701 | 63% |

**Reading it:** linear models prove the relationship isn't a straight line; AdaBoost chases noisy outliers and finishes last; bagged ensembles, KNN and the MLP win because degradation is non-linear and local — similar sensor states → similar RUL. The 125 clip is worth 15 RMSE points (without it: 33.36).

![Prediction vs truth](figures/prediction_vs_truth.png)

## Classification — fail within 30 cycles?

25 of the 100 test engines truly fail within 30 cycles. Ranked by **Recall/F1/AUC** — missing a failing engine costs more than a false alarm.

| Rank | Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| 1 | **Naive Bayes** | **0.94** | 0.852 | **0.92** | **0.885** | **0.988** |
| 2 | SVM (RBF) | 0.93 | 0.821 | 0.92 | 0.868 | 0.979 |
| 3 | Logistic Regression | 0.92 | 0.815 | 0.88 | 0.846 | 0.978 |
| 4 | Random Forest | 0.92 | 0.905 | 0.76 | 0.826 | 0.984 |
| 5 | Extra Trees / Bagging | 0.92 | 0.947 | 0.72 | 0.818 | 0.985 |
| 6 | Decision Tree | 0.90 | 0.778 | 0.84 | 0.808 | 0.929 |
| 7 | MLP (Neural Net) | 0.91 | 0.900 | 0.72 | 0.800 | 0.983 |
| 8 | KNN / AdaBoost / Stacking | 0.90 | 0.895 | 0.68 | 0.773 | 0.977 |
| 9 | Gradient Boosting (Hist) | 0.89 | 0.889 | 0.64 | 0.744 | 0.980 |

**The surprise:** Naive Bayes assumes sensors are independent — false — yet it wins, because the fail-soon signal is a strong shift in sensor means, which Gaussian NB reads directly. Tree ensembles rank engines superbly (AUC ≈ 0.985) but are conservative at the default 0.5 threshold; lowering the alarm threshold trades precision for recall.

![ROC curves](figures/roc_curves.png)

**Three health states** (Critical ≤20 / Warning 21–50 / Healthy >50; test 16/17/67): MLP best (Accuracy 0.89, macro-F1 0.833), Random Forest 0.824, SVM 0.823.

## Unsupervised — PCA & K-Means

PCA compresses 14 sensors into 2 components holding **79.2%** of the variance (PC1 64.3% + PC2 15.0%), and near-failure cycles separate visibly. K-Means (k=3, **no labels**) finds clusters with mean true RUL **154.6 / 104.6 / 21.5 cycles** — a near-failure group discovered without ever being told what failure is (silhouette 0.266).

![PCA coloured by RUL](figures/pca_rul.png)

## Run it

```bash
pip install -r requirements.txt
python turbofan.py            # v1 baseline: Random Forest, RMSE 18.26
python build_all_methods.py   # every method + all figures/tables
jupyter notebook Predict_Failure_All_ML_Methods.ipynb
```

| File | What it is |
|---|---|
| `Predict_Failure_All_ML_Methods.ipynb` | **Start here** — all methods, executed |
| `Predict_Failure_RUL.ipynb` | v1 notebook — Random Forest deep dive |
| `turbofan.py` | 10-line core model + honest checks |
| `build_all_methods.py` | Regenerates every table, figure and metric |
| `build_project.py` | Regenerates v1 figures/metrics |
| `results/` | Comparison CSVs, metrics JSON, per-engine predictions |
| `figures/` | All charts used in this README and the frontend |
| `data/` | NASA FD001 train/test/RUL files |
| `index.html` · `app.js` · `styles.css` · `data.js` | Live frontend (GitHub Pages, served from repo root) |
| `docs/` | Project documentation page |

## Honest limits & next steps

- One newest reading can't see the *trend* — the worst misses are engines that still look healthy near failure. Rolling window features (10-cycle mean/std/slope) were tested and scored worse (Random Forest RMSE 20.71 vs 18.26 baseline; NASA PHM score 1,946 vs 962), so the next step is a trained sequence model (LSTM/1D-CNN) on recent cycles, not hand-rolled windows.
- The 125 clip under-predicts healthy engines by design, in exchange for accuracy near failure.
- RMSE treats early/late errors equally; NASA's asymmetric PHM score punishes late predictions harder — the right metric for real maintenance decisions.

## Data & citation

NASA Prognostics Center of Excellence, **C-MAPSS Turbofan Engine Degradation Simulation Data Set (FD001)**.
Saxena, A., Goebel, K., Simon, D. & Eklund, N. (2008). *Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation.* PHM08.
Official source: [NASA Ames Prognostics Center of Excellence — datasets](https://www.nasa.gov/ames/intelligent-systems/pcoe/datasets/). Files here via the GitHub mirror [NicolasDeHorta/CMAPSSData](https://github.com/NicolasDeHorta/CMAPSSData) (NASA PCoE distribution). U.S. government work — cite NASA Ames PCoE.

## Author

**Hafiz Muhammad Hamza Khalid** — BSCS, Lahore Garrison University · [@HxSageterrius](https://github.com/HxSageterrius)

Code: MIT License (see `LICENSE`). Dataset: NASA PCoE, cite as above.

