import json, os, joblib, pandas as pd
from flask import Flask, jsonify, request, send_from_directory

app = Flask(__name__)
clf = joblib.load("models/classifier.joblib")
hist = pd.read_csv("outputs/history.csv")
fore = pd.read_csv("outputs/forecast_next_month.csv")
clus = pd.read_csv("outputs/district_clusters.csv")

@app.get("/")
def home():
    return send_from_directory("web", "index.html")

@app.get("/api/data")
def data():
    series = {}
    for (d, s), g in hist.sort_values("date").groupby(["district", "stream"]):
        series.setdefault(d, {})[s] = {"dates": g.date.str[:7].tolist()[-36:], "tons": g.tons.round(1).tolist()[-36:]}
    for r in fore.itertuples():
        series[r.district][r.stream].update(next=r.forecast_tons, month=r.date[:7])
    target = clus.groupby("cluster")["share_Refuse"].mean().idxmax()
    rows = [dict(r, priority=bool(r["cluster"] == target)) for r in clus.to_dict("records")]
    return jsonify(series=series, districts=rows, metrics=json.load(open("outputs/metrics.json")))

@app.post("/api/predict")
def predict():
    x = request.get_json()
    cols = ["weight_kg", "volume_l", "moisture_pct", "recyclable_pct", "source", "collection_type"]
    p = clf.predict_proba(pd.DataFrame([{c: x[c] for c in cols}]))[0]
    return jsonify(sorted(zip(clf.classes_.tolist(), p.tolist()), key=lambda t: -t[1]))

COLS = ["weight_kg", "volume_l", "moisture_pct", "recyclable_pct", "source", "collection_type"]

@app.post("/api/image")
def image():
    if not os.path.exists("models/image_model.joblib"):
        return jsonify(error="Run python train_image.py first, then restart the server."), 503
    try:
        from PIL import Image
        from vision import embed
        m = joblib.load("models/image_model.joblib")
        x = embed([Image.open(request.files["file"].stream)]).numpy()
        p = m.predict_proba(x)[0]
        unsure = bool(p.max() < 0.7)
        if os.path.exists("models/image_refs.joblib"):
            ref, limit = joblib.load("models/image_refs.joblib")
            unsure = unsure or bool((ref @ (x[0] / (x[0] ** 2).sum() ** .5)).max() < limit)
    except Exception as e:
        return jsonify(error=f"Could not read that image: {e}"), 400
    return jsonify(probs=sorted(zip(m.classes_.tolist(), p.tolist()), key=lambda t: -t[1]), unsure=unsure)

@app.post("/api/batch")
def batch():
    try:
        d = pd.read_csv(request.files["file"])
        p = clf.predict_proba(d[COLS])
    except Exception as e:
        return jsonify(error=f"The CSV needs these columns: {', '.join(COLS)}. ({e})"), 400
    return jsonify([[clf.classes_[r.argmax()], float(r.max())] for r in p])

@app.get("/api/image-metrics")
def image_metrics():
    f = "outputs/image_metrics.json"
    return jsonify(json.load(open(f)) if os.path.exists(f) else None)

@app.get("/api/sample/<cls>")
def sample(cls):
    """A TrashNet photo from the held-out 20%, so the model never trained on it."""
    import random, zipfile
    from sklearn.model_selection import train_test_split
    if not os.path.exists("data/trashnet.zip"):
        return "Run train_image.py first", 503
    z = zipfile.ZipFile("data/trashnet.zip")
    names = [n for n in z.namelist() if n.endswith(".jpg") and "__MACOSX" not in n]
    y = [n.split("/")[-2] for n in names]
    test = train_test_split(names, y, test_size=.2, stratify=y, random_state=42)[1]
    pool = [n for n in test if n.split("/")[-2] == cls]
    if not pool:
        return "Unknown class", 404
    return z.read(random.choice(pool)), 200, {"Content-Type": "image/jpeg", "Cache-Control": "no-store"}

@app.post("/api/explain")
def explain():
    """Logistic Regression: each input's push towards the predicted class = weight x scaled value."""
    x = request.get_json()
    row = pd.DataFrame([{c: x[c] for c in COLS}])
    prep, m = clf.named_steps["prep"], clf.named_steps["model"]
    if not hasattr(m, "coef_"):
        return jsonify([])
    k = int(m.predict_proba(prep.transform(row))[0].argmax())
    push = (m.coef_[k] - m.coef_.mean(0)) * prep.transform(row)[0]
    out = {}
    for name, v in zip(prep.get_feature_names_out(), push):
        col = next(c for c in COLS if name.split("__")[1].startswith(c))
        out[col] = out.get(col, 0) + float(v)
    return jsonify(sorted(out.items(), key=lambda t: -abs(t[1])))

if __name__ == "__main__":
    app.run(port=5050)
