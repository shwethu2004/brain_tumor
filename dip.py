"""All image-processing functions (stages 1-5). app.py and train.py both import this file."""
import cv2
import numpy as np
import pywt
from skimage.feature import graycomatrix, graycoprops
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import f_classif

SIZE = 256


# ---------- 1. Acquisition ----------
def load_image(data: bytes, name: str):
    """Validate and decode an image. Returns (3-channel BGR uint8, info dict)."""
    ext = name.lower().rsplit(".", 1)[-1]
    if ext not in ("tif", "tiff", "png", "jpg", "jpeg", "bmp"):
        raise ValueError(f"Unsupported file type: .{ext}")
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError("File is corrupt or is not an image.")
    h, w = img.shape[:2]
    if min(h, w) < 64 or max(h, w) > 4096:
        raise ValueError(f"Image is {w}x{h}; it must be between 64 and 4096 pixels per side.")
    channels = 1 if img.ndim == 2 else img.shape[2]
    info = {"file": name, "width": w, "height": h, "channels": channels, "dtype": str(img.dtype)}
    if img.dtype != np.uint8:
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if channels == 1:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif channels == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img, info


def resize(img, nearest=False):
    return cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_NEAREST if nearest else cv2.INTER_AREA)


def flair(img):
    """Middle channel. In the LGG dataset the 3 channels are pre-contrast, FLAIR, post-contrast."""
    return img[:, :, 1]


# ---------- 2. Enhancement ----------
def equalize(g):
    return cv2.equalizeHist(g)


def clahe(g, clip=2.0):
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8)).apply(g)


def smooth(g, method="Median", k=3):
    if method == "Gaussian":
        return cv2.GaussianBlur(g, (k, k), 0)
    if method == "Median":
        return cv2.medianBlur(g, k)
    if method == "Bilateral":
        return cv2.bilateralFilter(g, k * 2 + 1, 50, 50)
    return cv2.fastNlMeansDenoising(g, None, 10, 7, 21)


def sharpen(g, amount=1.0):
    """Unsharp masking."""
    return cv2.addWeighted(g, 1 + amount, cv2.GaussianBlur(g, (5, 5), 0), -amount, 0)


def quality(ref, out):
    mse = float(np.mean((ref.astype(float) - out.astype(float)) ** 2))
    return {"MSE": mse,
            "PSNR (dB)": float("inf") if mse == 0 else float(peak_signal_noise_ratio(ref, out)),
            "SSIM": float(structural_similarity(ref, out, data_range=255))}


# ---------- 3. Frequency ----------
def spectrum(g):
    s = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(g))))
    return cv2.normalize(s, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def fft_filter(g, radius=30, high=False):
    """Gaussian low-pass or high-pass filter in the Fourier domain."""
    h, w = g.shape
    y, x = np.ogrid[-(h // 2):h - h // 2, -(w // 2):w - w // 2]
    mask = np.exp(-(x * x + y * y) / (2.0 * radius ** 2))
    if high:
        mask = 1 - mask
    out = np.real(np.fft.ifft2(np.fft.ifftshift(np.fft.fftshift(np.fft.fft2(g)) * mask)))
    if high:
        out = np.abs(out)
    return np.clip(out, 0, 255).astype(np.uint8)


def wavelet_compress(g, keep=0.10, wavelet="haar", level=3):
    """Keep only the largest `keep` fraction of wavelet coefficients and reconstruct."""
    coeffs = pywt.wavedec2(g.astype(float), wavelet, level=level)
    arr, slices = pywt.coeffs_to_array(coeffs)
    thr = np.quantile(np.abs(arr), 1 - keep)
    arr = np.where(np.abs(arr) >= thr, arr, 0)
    rec = pywt.waverec2(pywt.array_to_coeffs(arr, slices, output_format="wavedec2"), wavelet)
    rec = np.clip(rec[:g.shape[0], :g.shape[1]], 0, 255).astype(np.uint8)
    return rec, np.count_nonzero(arr) / arr.size


# ---------- 4. Segmentation ----------
KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))


def largest(mask):
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    if n <= 1:
        return np.zeros(mask.shape, np.uint8)
    return (lab == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])).astype(np.uint8) * 255


def brain_mask(g):
    m = largest((g > 10).astype(np.uint8))
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, KERNEL, iterations=2)


def segment_otsu(img):
    """Baseline: global Otsu threshold."""
    g = flair(img)
    return cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]


def segment_adaptive(img, k=2.0):
    """Selected method: threshold = mean + k*std inside the brain, then morphology."""
    g = cv2.medianBlur(flair(img), 5)
    brain = cv2.erode(brain_mask(g), KERNEL, iterations=3)   # removes the skull rim
    if not brain.any():
        return np.zeros_like(g)
    vals = g[brain > 0]
    m = ((g > vals.mean() + k * vals.std()) & (brain > 0)).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, KERNEL)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, KERNEL, iterations=2)
    return largest(m)


def region_grow(img, tol=25):
    """Region-based method: grow from the brightest smoothed point inside the brain."""
    g = cv2.medianBlur(flair(img), 5)
    brain = cv2.erode(brain_mask(g), KERNEL, iterations=3)
    if not brain.any():
        return np.zeros_like(g)
    seed = cv2.minMaxLoc(cv2.GaussianBlur(g, (15, 15), 0), mask=brain)[3]
    ff = np.zeros((g.shape[0] + 2, g.shape[1] + 2), np.uint8)
    cv2.floodFill(g.copy(), ff, seed, 0, tol, tol,
                  cv2.FLOODFILL_MASK_ONLY | cv2.FLOODFILL_FIXED_RANGE | (255 << 8) | 8)
    return cv2.bitwise_and(ff[1:-1, 1:-1], brain)


def edges(g, method="Canny", low=50, high=150):
    if method == "Canny":
        return cv2.Canny(g, low, high)
    mag = np.hypot(cv2.Sobel(g, cv2.CV_64F, 1, 0), cv2.Sobel(g, cv2.CV_64F, 0, 1))
    return cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def dice_iou(pred, truth):
    p, t = pred > 0, truth > 0
    inter, total = (p & t).sum(), p.sum() + t.sum()
    if total == 0:
        return 1.0, 1.0
    return 2 * inter / total, inter / (total - inter)


# ---------- 5. Features ----------
def extract_features(img, k=2.0):
    """Features come from the image only, never from the doctor's mask (that would leak the answer)."""
    img = resize(img)
    g = flair(img)
    brain = brain_mask(g) > 0
    if not brain.any():
        brain = np.ones(g.shape, bool)
    region = segment_adaptive(img, k)
    f = {}

    # colour / intensity, per MRI channel
    for i, name in enumerate(["pre", "flair", "post"]):
        v = img[:, :, i][brain].astype(float)
        f[f"{name}_mean"], f[f"{name}_std"] = v.mean(), v.std()
        f[f"{name}_p95"], f[f"{name}_p99"] = np.percentile(v, 95), np.percentile(v, 99)
        f[f"{name}_skew"] = ((v - v.mean()) ** 3).mean() / (v.std() ** 3 + 1e-6)

    # shape of the candidate region
    area = float((region > 0).sum())
    cnts = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    per = sum(cv2.arcLength(c, True) for c in cnts)
    hull = sum(cv2.contourArea(cv2.convexHull(c)) for c in cnts)
    w, h = (cv2.boundingRect(cnts[0])[2:] if cnts else (0, 0))
    f["area_ratio"] = area / brain.sum()
    f["perimeter"] = per
    f["circularity"] = 4 * np.pi * area / per ** 2 if per else 0
    f["solidity"] = min(area / hull, 1) if hull else 0
    f["aspect_ratio"] = w / h if h else 0
    f["extent"] = area / (w * h) if w * h else 0
    f["region_contrast"] = (g[region > 0].mean() - g[brain].mean()) if area else 0

    # texture (GLCM, 32 grey levels, background pairs removed)
    q = np.where(brain, g // 8 + 1, 0).astype(np.uint8)
    glcm = graycomatrix(q, [1, 3], [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4], levels=33,
                        symmetric=True)[1:, 1:].astype(float)
    glcm /= glcm.sum(axis=(0, 1), keepdims=True) + 1e-12
    for prop in ["contrast", "dissimilarity", "homogeneity", "energy", "correlation"]:
        vals = graycoprops(glcm, prop)
        f[f"glcm_{prop}_d1"], f[f"glcm_{prop}_d3"] = vals[0].mean(), vals[1].mean()
    return {key: float(v) for key, v in f.items()}


class FeatureSelector(BaseEstimator, TransformerMixin):
    """Drops columns in 3 documented steps. Learns from training data only."""

    def __init__(self, corr_limit=0.95, top_k=20):
        self.corr_limit = corr_limit
        self.top_k = top_k

    def fit(self, X, y):
        X = np.asarray(X, float)
        reason = {}
        alive = []
        for j in range(X.shape[1]):
            if X[:, j].std() < 1e-8:
                reason[j] = "constant value, carries no information"
            else:
                alive.append(j)
        score = np.zeros(X.shape[1])
        score[alive] = np.nan_to_num(f_classif(X[:, alive], y)[0])
        kept = []
        corr = np.nan_to_num(np.corrcoef(X, rowvar=False)) if len(alive) > 1 else None
        for j in sorted(alive, key=lambda c: -score[c]):
            twin = next((i for i in kept if abs(corr[i, j]) > self.corr_limit), None)
            if twin is None:
                kept.append(j)
            else:
                reason[j] = f"duplicate of column {twin} (correlation {abs(corr[twin, j]):.2f})"
        for j in kept[self.top_k:]:
            reason[j] = f"weak link to tumor label (F-score {score[j]:.1f}, outside top {self.top_k})"
        self.support_ = sorted(kept[:self.top_k])
        self.reason_, self.score_ = reason, score
        return self

    def transform(self, X):
        return np.asarray(X, float)[:, self.support_]
