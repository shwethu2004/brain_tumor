"""Stages 6 and 8: train on a small balanced subset, evaluate on unseen patients.
Usage:  python train.py --data data/kaggle_3m
"""
import argparse, json, re, shutil, time
from pathlib import Path

import cv2
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import dip

SEED = 42


def read(path, flag=cv2.IMREAD_COLOR):
    img = cv2.imread(str(path), flag)
    if img is None:
        raise SystemExit(f"Could not read {path}")
    return img


def index_dataset(root, per_class):
    rows = []
    for m in sorted(Path(root).rglob("*_mask.tif")):
        img = m.with_name(m.name.replace("_mask", ""))
        if img.exists():
            patient = re.sub(r"_\d{8}$", "", m.parent.name)
            rows.append((str(img), str(m), patient, int(read(m, 0).max() > 0)))
    if not rows:
        raise SystemExit(f"No images found under '{root}'. Point --data at the kaggle_3m folder.")
    df = pd.DataFrame(rows, columns=["image", "mask", "patient", "label"])
    n = min(per_class, df.label.value_counts().min())
    return pd.concat([g.sample(n, random_state=SEED) for _, g in df.groupby("label")]).reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/kaggle_3m")
    ap.add_argument("--per-class", type=int, default=400, help="images per class")
    a = ap.parse_args()
    for d in ("models", "reports", "sample_images"):
        Path(d).mkdir(exist_ok=True)

    df = index_dataset(a.data, a.per_class)
    tr, te = next(GroupShuffleSplit(1, test_size=0.25, random_state=SEED).split(df, df.label, df.patient))
    train, test = df.iloc[tr], df.iloc[te]
    print(f"{len(df)} images | train {len(train)} ({train.patient.nunique()} patients) | "
          f"test {len(test)} ({test.patient.nunique()} patients)")

    # tune the segmentation threshold on TRAINING tumor slices only
    tumor = train[train.label == 1]
    pairs = [(dip.resize(read(r.image)), dip.resize(read(r["mask"], 0), True)) for _, r in tumor.iterrows()]
    ks = [1.0, 1.5, 2.0, 2.5, 3.0]
    scores = [np.mean([dip.dice_iou(dip.segment_adaptive(i, k), m)[0] for i, m in pairs]) for k in ks]
    k = ks[int(np.argmax(scores))]
    print(f"Best segmentation k = {k} (training Dice {max(scores):.3f})")

    print("Extracting features...")
    t0 = time.time()
    X = pd.DataFrame([dip.extract_features(read(p), k) for p in df.image])
    feat_ms = (time.time() - t0) / len(df) * 1000
    X.assign(label=df.label, patient=df.patient,
             split=np.where(df.index.isin(te), "test", "train")).to_csv("reports/features.csv", index=False)
    Xtr, Xte, ytr, yte = X.iloc[tr], X.iloc[te], train.label, test.label

    models = {
        "Logistic Regression (baseline)": LogisticRegression(max_iter=5000),
        "SVM (RBF)": SVC(probability=True, random_state=SEED),
        "Random Forest": RandomForestClassifier(200, min_samples_leaf=2, random_state=SEED),
    }
    results, fitted = [], {}
    for name, clf in models.items():
        pipe = make_pipeline(dip.FeatureSelector(), StandardScaler(), clf)
        cv = cross_val_score(pipe, Xtr, ytr, groups=train.patient, cv=GroupKFold(5), scoring="f1")
        t0 = time.time()
        pipe.fit(Xtr, ytr)
        fit_s = time.time() - t0
        t0 = time.time()
        pred = pipe.predict(Xte)
        pred_ms = (time.time() - t0) / len(Xte) * 1000
        results.append({"Model": name, "CV F1 (train)": cv.mean(), "Accuracy": accuracy_score(yte, pred),
                        "Precision": precision_score(yte, pred, zero_division=0),
                        "Recall": recall_score(yte, pred), "F1": f1_score(yte, pred),
                        "ROC AUC": roc_auc_score(yte, pipe.predict_proba(Xte)[:, 1]),
                        "Train time (s)": fit_s, "Predict ms/image": pred_ms})
        fitted[name] = pipe
    res = pd.DataFrame(results).round(3)
    res.to_csv("reports/model_comparison.csv", index=False)
    best = res.loc[res["CV F1 (train)"].idxmax(), "Model"]   # chosen without looking at test scores
    print(res.to_string(index=False), f"\nSelected: {best}")

    ConfusionMatrixDisplay.from_predictions(yte, fitted[best].predict(Xte), display_labels=["No tumor", "Tumor"])
    plt.title(best)
    plt.savefig("reports/confusion_matrix.png", dpi=150, bbox_inches="tight")

    sel = fitted[best].steps[0][1]
    cols = list(X.columns)
    rows = []
    for j, c in enumerate(cols):
        why = sel.reason_.get(j, "kept")
        why = re.sub(r"column (\d+)", lambda m: cols[int(m.group(1))], why)
        rows.append({"feature": c, "status": "KEPT" if j in sel.support_ else "REMOVED",
                     "reason": why, "F_score": round(float(sel.score_[j]), 2)})
    pd.DataFrame(rows).to_csv("reports/feature_selection.csv", index=False)

    seg = []
    methods = {"Otsu (baseline)": dip.segment_otsu, "Region growing": dip.region_grow,
               "Adaptive + morphology (selected)": lambda i: dip.segment_adaptive(i, k)}
    tpairs = [(dip.resize(read(r.image)), dip.resize(read(r["mask"], 0), True))
              for _, r in test[test.label == 1].iterrows()]
    for name, fn in methods.items():
        t0 = time.time()
        s = [dip.dice_iou(fn(i), m) for i, m in tpairs]
        seg.append({"Method": name, "Dice": np.mean([x[0] for x in s]), "IoU": np.mean([x[1] for x in s]),
                    "ms/image": (time.time() - t0) / len(tpairs) * 1000})
    seg = pd.DataFrame(seg).round(3)
    seg.to_csv("reports/segmentation_comparison.csv", index=False)
    print(seg.to_string(index=False))

    joblib.dump({"model": fitted[best], "name": best, "columns": cols, "k": k}, "models/model.joblib", compress=3)
    json.dump({"images": len(df), "train": len(train), "test": len(test), "patients": int(df.patient.nunique()),
               "selected_model": best, "k": k, "feature_ms_per_image": round(feat_ms, 1)},
              open("reports/summary.json", "w"), indent=2)

    for old in Path("sample_images").glob("*.tif"):
        old.unlink()
    for label, group in test.groupby("label"):
        for _, r in group.sample(min(4, len(group)), random_state=SEED).iterrows():
            tag = "tumor" if label else "normal"
            stem = f"{tag}_{Path(r.image).stem}"
            shutil.copy(r.image, f"sample_images/{stem}.tif")
            shutil.copy(r["mask"], f"sample_images/{stem}_mask.tif")
    print("Done. Model, reports and sample images saved.")


if __name__ == "__main__":
    main()
