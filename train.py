"""Train forecasting, classification and clustering models. Run: python train.py"""
import json, joblib, numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, classification_report, confusion_matrix, silhouette_score
from sklearn.cluster import KMeans

def prep(num, cat):
    return ColumnTransformer([("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num),
                              ("cat", OneHotEncoder(handle_unknown="ignore"), cat)], sparse_threshold=0)
metrics = {}

# 1. Forecasting: next month's tonnage per district and stream (NYC DSNY data)
r = pd.read_csv("data/dsny_monthly_tonnage.csv", thousands=",")
r["date"] = pd.to_datetime(r.MONTH.str.replace(" ", ""), format="%Y/%m")
r["district"] = r.BOROUGH + " " + r.COMMUNITYDISTRICT.astype(str).str.zfill(2)
r["Organics"] = r[["RESORGANICSTONS", "SCHOOLORGANICTONS"]].fillna(0).sum(axis=1)
r = r.rename(columns={"REFUSETONSCOLLECTED": "Refuse", "PAPERTONSCOLLECTED": "Paper", "MGPTONSCOLLECTED": "Metal/Glass/Plastic"})
streams = ["Refuse", "Paper", "Metal/Glass/Plastic", "Organics"]
r = r[r.date >= "2015-01-01"]
d = r.melt(["date", "district"], streams, "stream", "tons").dropna().sort_values(["district", "stream", "date"])
def features(x):
    x = x.sort_values(["district", "stream", "date"]).copy()
    g = x.groupby(["district", "stream"])["tons"]
    for l in (1, 2, 3, 12): x[f"lag_{l}"] = g.shift(l)
    x["mean_3"] = g.transform(lambda s: s.shift(1).rolling(3).mean())
    x["month"] = x.date.dt.month.astype(str)
    x["time"] = (x.date.dt.year - 2015) * 12 + x.date.dt.month
    return x
m = features(d).dropna()
num, cat = ["lag_1", "lag_2", "lag_3", "lag_12", "mean_3", "time"], ["district", "stream", "month"]
last = m.date.max()
test_start, val_start = last - pd.DateOffset(months=11), last - pd.DateOffset(months=23)
tr, va, te = m[m.date < val_start], m[(m.date >= val_start) & (m.date < test_start)], m[m.date >= test_start]
def scores(y, p): return {"MAE": mean_absolute_error(y, p), "RMSE": mean_squared_error(y, p) ** .5, "R2": r2_score(y, p)}
regs = {"Linear Regression": LinearRegression(), "Random Forest": RandomForestRegressor(n_estimators=100, min_samples_leaf=3, random_state=42, n_jobs=-1),
        "Gradient Boosting": HistGradientBoostingRegressor(random_state=42)}
val = {"Baseline (last month)": scores(va.tons, va.lag_1), "Baseline (last year)": scores(va.tons, va.lag_12)}
test = {"Baseline (last month)": scores(te.tons, te.lag_1), "Baseline (last year)": scores(te.tons, te.lag_12)}
pipes = {}
for n, reg in regs.items():
    p = Pipeline([("prep", prep(num, cat)), ("model", reg)])
    val[n] = scores(va.tons, p.fit(tr[num+cat], tr.tons).predict(va[num+cat]))
    fit = pd.concat([tr, va])
    test[n] = scores(te.tons, p.fit(fit[num+cat], fit.tons).predict(te[num+cat])); pipes[n] = p
best = min(regs, key=lambda n: val[n]["MAE"])
model = pipes[best].fit(m[num+cat], m.tons)
joblib.dump(model, "models/forecaster.joblib", compress=3)
metrics["forecasting"] = {"best": best, "validation": val, "test": test}
nxt = d[["district", "stream"]].drop_duplicates().assign(date=d.date.max() + pd.DateOffset(months=1))
f = features(pd.concat([d, nxt])).query("date == @nxt.date.iloc[0]").dropna(subset=num).copy()
f["forecast_tons"] = model.predict(f[num+cat]).clip(0).round(1)
f[["date", "district", "stream", "forecast_tons"]].to_csv("outputs/forecast_next_month.csv", index=False)
d.to_csv("outputs/history.csv", index=False)

# 2. Classification
w = pd.read_csv("data/waste_items.csv")
num, cat = ["weight_kg", "volume_l", "moisture_pct", "recyclable_pct"], ["source", "collection_type"]
Xtr, Xte, ytr, yte = train_test_split(w[num+cat], w.category, test_size=.2, stratify=w.category, random_state=42)
clfs = {"Logistic Regression": LogisticRegression(max_iter=2000), "Random Forest": RandomForestClassifier(n_estimators=200, min_samples_leaf=2, random_state=42),
        "Gradient Boosting": HistGradientBoostingClassifier(random_state=42)}
cv = {n: cross_val_score(Pipeline([("prep", prep(num, cat)), ("model", c)]), Xtr, ytr, cv=5, scoring="f1_macro").mean() for n, c in clfs.items()}
best = max(cv, key=cv.get)
p = Pipeline([("prep", prep(num, cat)), ("model", clfs[best])]).fit(Xtr, ytr); pred = p.predict(Xte)
joblib.dump(p, "models/classifier.joblib", compress=3)
metrics["classification"] = {"best": best, "cv_f1_macro": cv, "test_report": classification_report(yte, pred, output_dict=True),
                             "labels": list(p.classes_), "confusion_matrix": confusion_matrix(yte, pred).tolist()}

# 3. Clustering districts on the latest 12 months
t = d[d.date > d.date.max() - pd.DateOffset(months=12)].pivot_table(index="district", columns="stream", values="tons", aggfunc="mean").fillna(0)
prof = t.div(t.sum(axis=1), axis=0).add_prefix("share_")
prof["tons_per_month"] = t.sum(axis=1)
X = StandardScaler().fit_transform(prof)
sil = {k: silhouette_score(X, KMeans(k, n_init=20, random_state=42).fit_predict(X)) for k in range(2, 7)}
k = max(sil, key=sil.get)
prof["cluster"] = KMeans(k, n_init=20, random_state=42).fit_predict(X)
prof.to_csv("outputs/district_clusters.csv")
metrics["clustering"] = {"k": k, "silhouette": sil, "profiles": prof.groupby("cluster").mean().to_dict("index"), "sizes": prof.cluster.value_counts().to_dict()}
json.dump(metrics, open("outputs/metrics.json", "w"), indent=2, default=float)
