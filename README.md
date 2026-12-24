# AI-Based Intelligent Image Processing and Analysis System (DSC4019)
Domain: brain tumor analysis in MRI. For study only, not for diagnosis.

## A. Dataset
**LGG MRI Segmentation** (Mateusz Buda): https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation

Why this one (say this in the review):
1. It has doctor-drawn masks, so segmentation can be scored with Dice and IoU. Yes/No folder datasets cannot do that.
2. The same masks give a tumor / no-tumor label, so one dataset covers segmentation and classification.
3. Images are small 2D 256x256 files, unlike 3D BraTS volumes, so a normal laptop can handle them.
4. Each folder is one patient, so we can test on patients the model has never seen.

We use a **balanced subset**: up to 400 tumor + 400 normal slices (not all of them), to keep training light.
Change it with `--per-class`. Source: TCGA lower-grade glioma scans from The Cancer Imaging Archive.
Check the licence on the Kaggle page and keep this credit.

## B. Run in VS Code
1. Install **Python 3.12** (tick "Add Python to PATH"), **VS Code**, its **Python extension**, and **Git**.
2. Unzip the project. In VS Code: File > Open Folder > `brain_tumor_project`.
3. Terminal > New Terminal, then (Windows):

       py -3.12 -m venv .venv
       .venv\Scripts\python -m pip install -r requirements.txt

   Mac/Linux: `python3.12 -m venv .venv`, then use `.venv/bin/python` instead of `.venv\Scripts\python`.
4. Download the dataset from the link above (free Kaggle login). Unzip it and copy the `kaggle_3m`
   folder to `brain_tumor_project/data/kaggle_3m`.
5. Train (creates the model, reports and test images):

       .venv\Scripts\python train.py --data data/kaggle_3m

6. Open the app:

       .venv\Scripts\python -m streamlit run app.py

## C. Put it online free (Streamlit Community Cloud)
Do this **after** training, so `models/`, `reports/` and `sample_images/` are included.
1. Create a free account at https://github.com.
2. VS Code > Source Control icon > **Publish to GitHub** > choose a **public** repository.
   `data/` is excluded automatically.
3. Go to https://share.streamlit.io and sign in with GitHub.
4. Create app > deploy from GitHub > pick your repository, branch `main`, main file `app.py`.
5. In **Advanced settings** choose Python **3.12**, then Deploy.
6. Open the link in a private/incognito window to confirm your lecturer can see it without logging in.

The app sleeps after about 12 hours without visitors. Open it shortly before the review;
if it shows a wake-up button, click it.

## D. Files
| File | Job |
|---|---|
| dip.py | image processing: loading, enhancement, frequency, segmentation, features, column selection |
| train.py | subset, training, comparison, evaluation |
| app.py | Streamlit dashboard |

## E. Review questions
**Why did you remove feature columns?** (exact columns and reasons: `reports/feature_selection.csv`)
1. Constant columns carry no information.
2. Columns correlated above 0.95 repeat the same information, so the one more related to the label is kept.
3. Of the rest, the 20 with the highest ANOVA F-score are kept, to reduce overfitting on a small dataset.

The selection is learned from training data only (inside the pipeline), so the test set does not leak into it.
Patient ID, file name and mask are never features. Kaggle's `data.csv` (patient/genomic data) is not used,
because the project is about image processing.

**Why split by patient?** Neighbouring slices of one patient look alike. A random split would inflate the score.

**What are the 3 channels?** Pre-contrast, FLAIR and post-contrast MRI, not real colours. So the "colour
features" are intensity statistics per channel. Segmentation uses FLAIR, which the masks were drawn on.

**How was the model chosen?** By 5-fold patient-grouped cross-validation F1 on training data, not by test score.

**How was the segmentation threshold chosen?** k in mean + k*std was tuned on training tumor slices only.
Otsu is the baseline.

**Why not deep learning?** A feature-based classifier is allowed by the brief, trains on a CPU and can be explained.
A U-Net would probably segment better but needs a GPU.

**Metrics:** Dice/IoU (mask overlap), recall (tumors found; most important here), precision, F1, ROC AUC,
PSNR/SSIM/MSE (image change), milliseconds per image (efficiency).

## F. Limitations
One small dataset of one tumor grade; 2D only; threshold segmentation misses faint tumors;
sample images in the app come from the test set; not clinically validated.
