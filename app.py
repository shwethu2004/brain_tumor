
"""Stage 7: Streamlit dashboard. Run with:  streamlit run app.py"""
import io, json, time, zipfile
from pathlib import Path

import cv2
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import dip

ROOT = Path(__file__).parent
st.set_page_config(page_title="Brain MRI Analysis System", layout="wide")


@st.cache_resource
def load_model():
    p = ROOT / "models" / "model.joblib"
    return joblib.load(p) if p.exists() else None


def show(items):
    for col, (title, im) in zip(st.columns(len(items)), items):
        col.image(cv2.cvtColor(im, cv2.COLOR_BGR2RGB) if im.ndim == 3 else im,
                  caption=title, width="stretch")


def histogram(pairs):
    fig, ax = plt.subplots(1, len(pairs), figsize=(10, 2.8))
    for a, (title, im) in zip(ax, pairs):
        a.hist(im[im > 10], bins=64)
        a.set_title(title)
    st.pyplot(fig)
    plt.close(fig)


st.title("AI-Based Intelligent Image Processing and Analysis System")


bundle = load_model()
k = bundle["k"] if bundle else 2.0

samples = sorted(p for p in (ROOT / "sample_images").glob("*.tif") if not p.stem.endswith("_mask"))
upload = st.sidebar.file_uploader("Upload an MRI image", type=["tif", "tiff", "png", "jpg", "jpeg", "bmp"])
choice = st.sidebar.selectbox("...or pick a test image", ["-"] + [p.name for p in samples])
truth = None
try:
    if upload:
        raw, info = dip.load_image(upload.getvalue(), upload.name)
    elif choice != "-":
        path = ROOT / "sample_images" / choice
        raw, info = dip.load_image(path.read_bytes(), choice)
        mp = path.with_name(path.stem + "_mask.tif")
        if mp.exists():
            truth = dip.resize(cv2.imread(str(mp), 0), True)
    else:
        st.info("Upload an image or pick a test image from the sidebar.")
        st.stop()
except ValueError as e:
    st.error(str(e))
    st.stop()

img = dip.resize(raw)
gray = dip.flair(img)
tabs = st.tabs(["1 Input", "2 Enhancement", "3 Frequency", "4 Segmentation",
                "5 Features", "6 Prediction", "7 Export", "8 Evaluation"])

with tabs[0]:
    st.table(pd.DataFrame({"value": {key: str(v) for key, v in info.items()}}))
    if info["channels"] == 1:
        st.warning("Single-channel image. The model was trained on 3-channel MRI, so its prediction is unreliable.")
    show([("Input (256x256)", img), ("Grayscale", cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)),
          ("HSV (shown as colour)", cv2.cvtColor(img, cv2.COLOR_BGR2HSV)), ("FLAIR channel", gray)])

with tabs[1]:
    c1, c2, c3 = st.columns(3)
    method = c1.selectbox("Denoising", ["Median", "Gaussian", "Bilateral", "Non-local means"])
    ksize = c2.slider("Filter size", 3, 9, 3, 2)
    amount = c3.slider("Sharpening", 0.0, 3.0, 1.0)
    outs = {"Histogram equalization": dip.equalize(gray), "CLAHE contrast": dip.clahe(gray),
            method: dip.smooth(gray, method, ksize), "Sharpened": dip.sharpen(gray, amount)}
    show([("Original", gray)] + list(outs.items()))
    histogram([("Original", gray), ("Equalized", outs["Histogram equalization"]), ("CLAHE", outs["CLAHE contrast"])])
    st.dataframe(pd.DataFrame({n: dip.quality(gray, o) for n, o in outs.items()}).T)
    st.caption("PSNR/SSIM measure how much the output differs from the original, not diagnostic usefulness.")

with tabs[2]:
    radius = st.slider("Cut-off radius", 5, 100, 30)
    show([("FFT spectrum", dip.spectrum(gray)), ("Low-pass", dip.fft_filter(gray, radius)),
          ("High-pass", dip.fft_filter(gray, radius, True))])
    st.subheader("Wavelet compression")
    keep = st.slider("Coefficients kept (%)", 1, 50, 10)
    rec, used = dip.wavelet_compress(gray, keep / 100)
    show([("Original", gray), (f"Rebuilt from {used:.0%} of coefficients", rec)])
    st.write({n: round(v, 3) for n, v in dip.quality(gray, rec).items()})

with tabs[3]:
    method = st.radio("Edge detector", ["Canny", "Sobel"], horizontal=True)
    show([("Canny / Sobel edges", dip.edges(gray, method)), ("Brain mask", dip.brain_mask(gray))])
    masks = {"Otsu (baseline)": dip.segment_otsu(img), "Region growing": dip.region_grow(img),
             "Adaptive + morphology": dip.segment_adaptive(img, k)}
    show(list(masks.items()) + ([("Doctor's mask", truth)] if truth is not None else []))
    if truth is not None:
        st.dataframe(pd.DataFrame({n: dict(zip(["Dice", "IoU"], dip.dice_iou(m, truth))) for n, m in masks.items()}).T)
    region = masks["Adaptive + morphology"]
    overlay = img.copy()
    cv2.drawContours(overlay, cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], -1, (0, 0, 255), 2)
    show([("Candidate region outlined", overlay), ("Input", img)])

t0 = time.time()
feats = dip.extract_features(img, k)
feat_ms = (time.time() - t0) * 1000

with tabs[4]:
    table = pd.DataFrame({"value": feats})
    if bundle:
        sel = bundle["model"].steps[0][1]
        table["used by model"] = [i in sel.support_ for i in range(len(table))]
    st.dataframe(table, width="stretch")

pred_row = {}
with tabs[5]:
    if not bundle:
        st.warning("No trained model yet. Run `python train.py --data data/kaggle_3m` first.")
    else:
        x = pd.DataFrame([feats])[bundle["columns"]]
        t0 = time.time()
        p = float(bundle["model"].predict_proba(x)[0, 1])
        ms = (time.time() - t0) * 1000
        label = "Tumor" if p >= 0.5 else "No tumor"
        st.metric("Prediction", label, f"tumor probability {p:.0%}", delta_color="off")
        st.write(f"Model: {bundle['name']} · features {feat_ms:.0f} ms · prediction {ms:.0f} ms")
        pred_row = {"prediction": label, "tumor_probability": round(p, 4)}

with tabs[6]:
    row = pd.DataFrame([{**info, **pred_row, **feats}])
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("results.csv", row.to_csv(index=False))
        for name, im in [("input.png", img), ("mask.png", region), ("overlay.png", overlay)]:
            z.writestr(name, cv2.imencode(".png", im)[1].tobytes())
    st.download_button("Download results (.zip)", buf.getvalue(), "results.zip")

with tabs[7]:
    rep = ROOT / "reports"
    if not (rep / "summary.json").exists():
        st.warning("Run train.py to create the evaluation reports.")
    else:
        st.json(json.loads((rep / "summary.json").read_text()))
        for title, file in [("Classifiers (unseen patients)", "model_comparison.csv"),
                            ("Segmentation (unseen patients)", "segmentation_comparison.csv"),
                            ("Feature columns kept and removed", "feature_selection.csv")]:
            st.subheader(title)
            st.dataframe(pd.read_csv(rep / file), width="stretch", hide_index=True)
        st.image(str(rep / "confusion_matrix.png"), width=450)
    st.subheader("Limitations")
    st.markdown("- Small subset of one dataset (lower-grade glioma only)\n- 2D slices, not 3D volumes\n"
                "- Threshold segmentation misses faint tumors and can mark other bright tissue\n"
                "- Not validated for clinical use")
