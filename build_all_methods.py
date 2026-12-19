#!/usr/bin/env python3
"""Project 05 v2 — ALL ML methods: regression + classification + unsupervised.
Same FD001 data, same test protocol (last reading per test engine).
Regression target: RUL clipped at 125. Classification: fail within 30 cycles (binary)
and 3 health states (Critical <=20, Warning 21-50, Healthy >50).
"""
import json, time, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet, LogisticRegression
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.svm import SVR, SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import (RandomForestRegressor, RandomForestClassifier,
    ExtraTreesRegressor, ExtraTreesClassifier, HistGradientBoostingRegressor,
    HistGradientBoostingClassifier, AdaBoostRegressor, AdaBoostClassifier,
    BaggingRegressor, BaggingClassifier, StackingRegressor, StackingClassifier)
from sklearn.neural_network import MLPRegressor, MLPClassifier
from sklearn.metrics import (mean_squared_error, mean_absolute_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    roc_curve, confusion_matrix, classification_report)
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

ROOT = Path(__file__).parent; FIG = ROOT/"figures"; FIG.mkdir(exist_ok=True)
cols = (["unit","cycle","os1","os2","os3"]+[f"s{i}" for i in range(1,22)])
tr = pd.read_csv(ROOT/"data/train_FD001.txt", sep=r"\s+", header=None, names=cols)
te = pd.read_csv(ROOT/"data/test_FD001.txt", sep=r"\s+", header=None, names=cols)
true_rul = pd.read_csv(ROOT/"data/RUL_FD001.txt", header=None)[0].values

tr["RUL_true"] = tr.groupby("unit").cycle.transform("max") - tr.cycle
tr["RUL"] = tr.RUL_true.clip(upper=125)
S = [c for c in cols[5:] if tr[c].std() > 1e-3 and c != "s6"]  # 14 useful sensors
print("Sensors:", S)
Xtr, ytr = tr[S].values, tr.RUL.values
Xte = te.groupby("unit").last()[S].values
print(f"Xtr {Xtr.shape} Xte {Xte.shape}")

# ---------------- REGRESSION ----------------
regressors = {
 "Linear Regression": make_pipeline(StandardScaler(), LinearRegression()),
 "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
 "Lasso": make_pipeline(StandardScaler(), Lasso(alpha=0.1, max_iter=5000)),
 "ElasticNet": make_pipeline(StandardScaler(), ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=5000)),
 "KNN Regressor": make_pipeline(StandardScaler(), KNeighborsRegressor(10)),
 "Decision Tree": DecisionTreeRegressor(max_depth=12, random_state=0),
 "SVR (RBF)": make_pipeline(StandardScaler(), SVR(C=10, gamma="scale")),
 "Random Forest": RandomForestRegressor(300, min_samples_leaf=5, random_state=0, n_jobs=-1),
 "Extra Trees": ExtraTreesRegressor(300, min_samples_leaf=5, random_state=0, n_jobs=-1),
 "Gradient Boosting (Hist)": HistGradientBoostingRegressor(random_state=0),
 "AdaBoost": AdaBoostRegressor(DecisionTreeRegressor(max_depth=4, random_state=0), n_estimators=200, random_state=0),
 "Bagging": BaggingRegressor(DecisionTreeRegressor(random_state=0), n_estimators=100, random_state=0, n_jobs=-1),
 "MLP (Neural Net)": make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(64,32), max_iter=300, early_stopping=True, random_state=0)),
 "Stacking Ensemble": StackingRegressor(
    [("ridge", make_pipeline(StandardScaler(), Ridge())),
     ("knn", make_pipeline(StandardScaler(), KNeighborsRegressor(10))),
     ("hgb", HistGradientBoostingRegressor(random_state=0))],
    final_estimator=Ridge(), cv=3),
}
reg_rows, reg_preds = [], {}
for name, model in regressors.items():
    t0=time.time(); model.fit(Xtr, ytr); p = model.predict(Xte); dt=time.time()-t0
    rmse=float(np.sqrt(mean_squared_error(true_rul,p))); mae=float(mean_absolute_error(true_rul,p))
    r2=float(r2_score(true_rul,p)); w20=float(np.mean(np.abs(p-true_rul)<=20)*100)
    reg_rows.append({"model":name,"RMSE":round(rmse,2),"MAE":round(mae,2),"R2":round(r2,3),"within20_pct":round(w20,1),"train_s":round(dt,1)})
    reg_preds[name]=p; print(f"[REG] {name:28s} RMSE={rmse:6.2f} MAE={mae:5.2f} R2={r2:.3f} w20={w20:.0f}% ({dt:.0f}s)", flush=True)
reg_df = pd.DataFrame(reg_rows).sort_values("RMSE")
reg_df.to_csv(ROOT/"regression_comparison.csv", index=False)
print(reg_df.to_string(index=False))

# ---------------- CLASSIFICATION (binary: fail within 30) ----------------
ytr_bin = (tr.RUL_true.values <= 30).astype(int)
yte_bin = (true_rul <= 30).astype(int)
print(f"Binary train positives {ytr_bin.sum()}/{len(ytr_bin)} ({ytr_bin.mean()*100:.1f}%) test positives {yte_bin.sum()}/100")
classifiers = {
 "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced")),
 "KNN Classifier": make_pipeline(StandardScaler(), KNeighborsClassifier(10)),
 "SVM (RBF)": make_pipeline(StandardScaler(), SVC(C=1.0, probability=True, class_weight="balanced", random_state=0)),
 "Naive Bayes": make_pipeline(StandardScaler(), GaussianNB()),
 "Decision Tree": DecisionTreeClassifier(max_depth=8, random_state=0, class_weight="balanced"),
 "Random Forest": RandomForestClassifier(300, random_state=0, n_jobs=-1, class_weight="balanced"),
 "Extra Trees": ExtraTreesClassifier(300, random_state=0, n_jobs=-1, class_weight="balanced"),
 "Gradient Boosting (Hist)": HistGradientBoostingClassifier(random_state=0),
 "AdaBoost": AdaBoostClassifier(DecisionTreeClassifier(max_depth=3, random_state=0), n_estimators=200, random_state=0),
 "Bagging": BaggingClassifier(DecisionTreeClassifier(random_state=0), n_estimators=100, random_state=0, n_jobs=-1),
 "MLP (Neural Net)": make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64,32), max_iter=300, early_stopping=True, random_state=0)),
 "Stacking Ensemble": StackingClassifier(
    [("lr", make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced"))),
     ("knn", make_pipeline(StandardScaler(), KNeighborsClassifier(10))),
     ("hgb", HistGradientBoostingClassifier(random_state=0))],
    final_estimator=LogisticRegression(max_iter=1000), cv=3),
}
clf_rows, clf_probs, clf_preds = [], {}, {}
for name, model in classifiers.items():
    t0=time.time(); model.fit(Xtr, ytr_bin); p = model.predict(Xte)
    prob = model.predict_proba(Xte)[:,1] if hasattr(model,"predict_proba") else p.astype(float)
    dt=time.time()-t0
    acc=float(accuracy_score(yte_bin,p)); prec=float(precision_score(yte_bin,p,zero_division=0))
    rec=float(recall_score(yte_bin,p,zero_division=0)); f1=float(f1_score(yte_bin,p,zero_division=0))
    auc=float(roc_auc_score(yte_bin,prob))
    clf_rows.append({"model":name,"Accuracy":round(acc,3),"Precision":round(prec,3),"Recall":round(rec,3),"F1":round(f1,3),"ROC_AUC":round(auc,3),"train_s":round(dt,1)})
    clf_probs[name]=prob; clf_preds[name]=p
    print(f"[CLF] {name:28s} Acc={acc:.3f} P={prec:.3f} R={rec:.3f} F1={f1:.3f} AUC={auc:.3f} ({dt:.0f}s)", flush=True)
clf_df = pd.DataFrame(clf_rows).sort_values("F1", ascending=False)
clf_df.to_csv(ROOT/"classification_comparison.csv", index=False)
print(clf_df.to_string(index=False))
best_clf = clf_df.iloc[0]["model"]
print("Best classifier by F1:", best_clf)
print(classification_report(yte_bin, clf_preds[best_clf], target_names=["Healthy >30","Fail <=30"]))
print("Confusion matrix (best):\n", confusion_matrix(yte_bin, clf_preds[best_clf]))

# ---------------- MULTICLASS (3 health states) ----------------
def health(rul): return np.where(rul<=20,0,np.where(rul<=50,1,2))  # 0 Critical 1 Warning 2 Healthy
ytr_mc, yte_mc = health(tr.RUL_true.values), health(true_rul)
print("Multiclass test counts:", np.bincount(yte_mc))
mc_rows=[]
for name, model in {
 "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced")),
 "SVM (RBF)": make_pipeline(StandardScaler(), SVC(C=1.0, class_weight="balanced", random_state=0)),
 "Random Forest": RandomForestClassifier(300, random_state=0, n_jobs=-1, class_weight="balanced"),
 "Gradient Boosting (Hist)": HistGradientBoostingClassifier(random_state=0),
 "MLP (Neural Net)": make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64,32), max_iter=300, early_stopping=True, random_state=0)),
}.items():
    model.fit(Xtr,ytr_mc); p=model.predict(Xte)
    acc=float(accuracy_score(yte_mc,p)); f1m=float(f1_score(yte_mc,p,average="macro"))
    mc_rows.append({"model":name,"Accuracy":round(acc,3),"F1_macro":round(f1m,3)})
    print(f"[MC] {name:28s} Acc={acc:.3f} F1macro={f1m:.3f}", flush=True)
    if name=="Random Forest":
        print("RF multiclass confusion:\n", confusion_matrix(yte_mc,p))
        np.save(ROOT/"mc_rf_pred.npy", p)
mc_df=pd.DataFrame(mc_rows).sort_values("F1_macro",ascending=False)
mc_df.to_csv(ROOT/"multiclass_comparison.csv", index=False)

# ---------------- UNSUPERVISED: PCA + K-Means ----------------
scaler = StandardScaler(); Xtr_s = scaler.fit_transform(Xtr)
pca = PCA(2, random_state=0); Z = pca.fit_transform(Xtr_s)
print(f"PCA variance PC1={pca.explained_variance_ratio_[0]:.3f} PC2={pca.explained_variance_ratio_[1]:.3f} total={pca.explained_variance_ratio_.sum():.3f}")
km = KMeans(3, n_init=10, random_state=0); lab = km.fit_predict(Xtr_s)
sil = float(silhouette_score(Xtr_s[::5], lab[::5]))
print(f"KMeans silhouette (sample)={sil:.3f}")
for k in range(3):
    print(f" cluster {k}: n={(lab==k).sum()} mean true RUL={tr.RUL_true.values[lab==k].mean():.1f}")

# ---------------- PLOTS ----------------
# Regression RMSE bars
fig, ax = plt.subplots(figsize=(8,5))
d = reg_df.sort_values("RMSE", ascending=True)
ax.barh(d.model, d.RMSE, color=["#E65100" if m=="Random Forest" else "#1B2A4A" for m in d.model])
ax.axvline(43.07, color="red", ls="--", label="naive baseline 43.1")
for i,v in enumerate(d.RMSE): ax.text(v+0.4,i,f"{v:.1f}",va="center",fontsize=9)
ax.set_xlabel("RMSE (cycles, lower is better)"); ax.set_title("All regression methods — RUL prediction (100 unseen engines)")
ax.legend(); fig.tight_layout(); fig.savefig(FIG/"regression_comparison.png",dpi=200); plt.close(fig)
# Classification F1 + AUC
fig, ax = plt.subplots(figsize=(8,5))
d = clf_df.sort_values("F1", ascending=True); y=np.arange(len(d))
ax.barh(y-0.2, d.F1, height=0.4, label="F1", color="#1B2A4A"); ax.barh(y+0.2, d.ROC_AUC, height=0.4, label="ROC-AUC", color="#E65100")
ax.set_yticks(y); ax.set_yticklabels(d.model); ax.set_xlim(0,1.05)
ax.set_xlabel("score"); ax.set_title("All classification methods — fail within 30 cycles?")
ax.legend(); fig.tight_layout(); fig.savefig(FIG/"classification_comparison.png",dpi=200); plt.close(fig)
# ROC curves (top 5 by AUC)
fig, ax = plt.subplots(figsize=(7,5))
top5 = clf_df.sort_values("ROC_AUC",ascending=False).head(5).model
for name in top5:
    fpr,tpr,_ = roc_curve(yte_bin, clf_probs[name]); ax.plot(fpr,tpr,label=f"{name} (AUC {roc_auc_score(yte_bin,clf_probs[name]):.3f})")
ax.plot([0,1],[0,1],"k--",lw=1); ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate (Recall)")
ax.set_title("ROC curves — top 5 classifiers (fail within 30 cycles)"); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(FIG/"roc_curves.png",dpi=200); plt.close(fig)
# Confusion matrix best classifier
cm = confusion_matrix(yte_bin, clf_preds[best_clf])
fig, ax = plt.subplots(figsize=(5,4)); im=ax.imshow(cm,cmap="Blues")
ax.set_xticks([0,1]); ax.set_xticklabels(["Healthy","Fail ≤30"]); ax.set_yticks([0,1]); ax.set_yticklabels(["Healthy","Fail ≤30"])
ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(f"Confusion matrix — {best_clf}")
for i in range(2):
    for j in range(2): ax.text(j,i,str(cm[i,j]),ha="center",va="center",fontsize=14)
fig.tight_layout(); fig.savefig(FIG/"confusion_matrix.png",dpi=200); plt.close(fig)
# PCA scatter coloured by RUL
fig, ax = plt.subplots(figsize=(7,5))
sc=ax.scatter(Z[::3,0],Z[::3,1],c=tr.RUL.values[::3],s=4,cmap="viridis_r")
ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)"); ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
ax.set_title("PCA of sensors, coloured by RUL (yellow = near failure)")
fig.colorbar(sc,label="RUL (clipped 125)"); fig.tight_layout(); fig.savefig(FIG/"pca_rul.png",dpi=200); plt.close(fig)
# Best regressor pred vs truth
best_reg = reg_df.iloc[0]["model"]; p=reg_preds[best_reg]; order=np.argsort(true_rul)
fig, ax = plt.subplots(figsize=(8,4))
ax.fill_between(np.arange(100),true_rul[order]-20,true_rul[order]+20,color="#FBE9E7",label="±20 band")
ax.plot(true_rul[order],color="black",lw=2,label="true"); ax.scatter(np.arange(100),p[order],s=18,color="#E65100",label=best_reg)
ax.set_xlabel("100 unseen engines (sorted)"); ax.set_ylabel("cycles left"); ax.set_title(f"Best regressor: {best_reg}")
ax.legend(); fig.tight_layout(); fig.savefig(FIG/"best_regressor.png",dpi=200); plt.close(fig)

summary={"regression":reg_rows,"classification_binary":clf_rows,"classification_multiclass":mc_rows,
 "best_regressor":best_reg,"best_classifier_f1":best_clf,
 "pca_variance":[float(x) for x in pca.explained_variance_ratio_],"kmeans_silhouette":sil,
 "test_fail30_count":int(yte_bin.sum()),"sensors":S}
(ROOT/"metrics_all.json").write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2)[:3000]); print("DONE")
