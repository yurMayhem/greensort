"""Image classifier: frozen ImageNet MobileNetV3 features + Logistic Regression on TrashNet (MIT licence)."""
import io, json, os, urllib.request, zipfile, joblib, torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from vision import embed

ZIP = "data/trashnet.zip"
if not os.path.exists(ZIP):
    print("Downloading dataset (43 MB)...")
    urllib.request.urlretrieve("https://raw.githubusercontent.com/garythung/trashnet/master/data/dataset-resized.zip", ZIP + ".part")
    os.replace(ZIP + ".part", ZIP)
z = zipfile.ZipFile(ZIP)
names = [n for n in z.namelist() if n.endswith(".jpg") and "__MACOSX" not in n]
y = [n.split("/")[-2] for n in names]
X = []
for i in range(0, len(names), 64):
    X.append(embed([Image.open(io.BytesIO(z.read(n))) for n in names[i:i+64]]))
    print(f"{min(i+64, len(names))}/{len(names)} images")
X = torch.cat(X).numpy()
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, stratify=y, random_state=42)
m = LogisticRegression(max_iter=3000, C=0.5).fit(Xtr, ytr); p = m.predict(Xte)
joblib.dump(m, "models/image_model.joblib")
# familiarity check: similarity of a photo to its closest training photo
unit = lambda a: a / ((a ** 2).sum(1, keepdims=True) ** .5)
ref = unit(Xtr)
limit = float(sorted((unit(Xte) @ ref.T).max(1))[int(.02 * len(Xte))])
joblib.dump((ref, limit), "models/image_refs.joblib", compress=3)
json.dump({"labels": list(m.classes_), "images": len(names), "report": classification_report(yte, p, output_dict=True),
           "confusion_matrix": confusion_matrix(yte, p).tolist()}, open("outputs/image_metrics.json", "w"))
print(classification_report(yte, p))
