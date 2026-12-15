# AmroodCheck — Project Walkthrough & Notebook Cell Guide

---

## Page 1: End-to-End Project Walkthrough

**AmroodCheck** classifies guava ripeness into three stages (`0 = unripe`, `1 = semi-ripe`, `2 = ripe`) using **only your 150-image dataset** (`50` images per class from `amrood_images/`).

### How the Pipeline Flows (Step by Step)
1. **Data & Inventory (`src/inventory.py`)**: Reads all `150` images from `amrood_images/`, fixes EXIF orientation, checks for corrupt files (`0` found), measures border brightness (`mean=153.6, std=29.5`), computes 64-bit perceptual hashes (`96` connected-component groups at Hamming distance ≤ 6, `19` multi-image groups), and copies them cleanly into `data/images/{unripe,semi-ripe,ripe}/` (`AK-U1_01.jpg`–`AK-R50_01.jpg`).
2. **Leak-Free 65/35 Grouped Split (`src/split.py`)**: Uses `StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)` on `guava_id` to split into **99 training images** (`33` per class, `71` groups) and **51 held-out validation images** (`17` per class, `25` groups) with **0 overlapping groups**.
3. **Chroma-Based Preprocessing (`src/preprocess.py`)**: Fixes orientation, optionally white-balances using border pixels, pads to `224×224`, and segments the guava via `chroma > 18` + central connected-component selection + hole filling. This avoids dark vignetted paper corners and edge artifacts.
4. **Baselines & CNN (`src/baselines.py`, `src/cnn.py`)**:
   - **SVM (`C=1`)** and **Random Forest (`max_depth=5`)** trained on 13 foreground RGB/HSV features (WB Off and On) using 3-fold `GroupKFold`.
   - **MobileNetV2** with frozen convolutional features (`model.features`) and a 3-class linear head trained on original + augmented training views.
5. **Evaluation (`src/evaluate.py`)** on held-out validation (`N = 51`):
   - `MobileNetV2 (WB Off)`: **100.0%** accuracy (`1.000` macro-F1)
   - `SVM (WB Off)` & `Random Forest (WB Off)`: **98.0%** accuracy (`0.980` macro-F1)
   - `SVM (WB On)` & `Random Forest (WB On)`: **100.0%** accuracy (`1.000` macro-F1)
   - `MobileNetV2 (WB On)`: **98.0%** accuracy (`0.980` macro-F1)
6. **Explainability & Apps (`src/gradcam.py`, `app.py`, `server.py`, `ios/AmroodCheck/`)**:
   - **Grad-CAM**: Highlights influential regions on `MobileNetV2` `features[-1]` (`7×7` upsampled to `224×224`).
   - **Streamlit (`app.py`)**: Local web UI for uploading photos, toggling white balance, switching models, and viewing Grad-CAM.
   - **Standalone iPhone 8 App (`ios/AmroodCheck`)**: Bundles Core ML `AmroodCheckCNN.mlpackage`, `AmroodCheckCNN_WB.mlpackage`, and `AmroodCheckBaselines.json` (`SVM` + `Random Forest`) so all inference, Grad-CAM, locked Test Set Mode, persistent History, and Figma slice animations run **100% offline on iPhone** with no Mac server required.

---

## Page 2: Notebook Cells 00–06 (Loading, Balance & Samples)

Notebook: [notebooks/exploration.ipynb](../notebooks/exploration.ipynb) (20 cells total, executed top-to-bottom in `guava_venv`).

- **Cell 00 (Markdown — Title)**: Introduces the notebook goal: exploring the 150-image dataset (`50` per class) and comparing SVM, Random Forest, and MobileNetV2 in a simple step-by-step format.
- **Cells 01–02 (Section 1 — Load the dataset)**:
  - *What the code does*: Imports `pandas`, `matplotlib`, `seaborn`, and `PIL`; loads `data/dataset.csv` into `df`; prints `df.shape` (`(150, 36)`), checks `df.isnull().sum()` (all `0`), and previews the first 5 rows (`filename`, `filepath`, `guava_id`, `label`, `label_name`, `width`, `height`, `split`).
  - *How to explain it*: *"First we load our neat 150-row CSV and verify there are zero missing values before doing any analysis."*
- **Cells 03–04 (Section 2 — Inspect & Class Balance)**:
  - *What the code does*: Runs `pd.crosstab(df["split"], df["label_name"], margins=True)` and plots a grouped `sns.countplot` bar chart.
  - *Observed output*: `train` has `33/33/33 = 99` images; `validation` has `17/17/17 = 51` images; total `50/50/50 = 150`.
  - *How to explain it*: *"Every ripeness stage is balanced with 33 training and 17 validation images."*
- **Cells 05–06 (Section 3 — Sample Images)**:
  - *What the code does*: Filters `split == 'train'`, samples 3 random images per class (`random_state=42`), fixes EXIF rotation with `ImageOps.exif_transpose`, and plots a 3×3 image grid.
  - *How to explain it*: *"Looking at raw photos shows the guavas sit on white paper with shadows and varying room brightness."*

---

## Page 3: Notebook Cells 07–12 (Preprocessing, Features & Grouped Split)

- **Cells 07–08 (Section 4 — Preprocessing & Foreground Masks)**:
  - *What the code does*: Imports `prepare` from `src/preprocess.py` and displays 2 original photos per class next to their white-balanced, `224×224`-padded, chroma-masked model inputs (`mask.mean()` shows foreground area percentage).
  - *How to explain it*: *"Our chroma mask (`chroma > 18`) removes neutral white/grey paper corners and keeps only the colored guava."*
- **Cells 09–10 (Section 5 — Color Features)**:
  - *What the code does*: Uses `train_df` to plot `R_mean` vs `G_mean` (scatter plot) and `H_mean` by class (box plot) without white balance.
  - *How to explain it*: *"As guavas ripen from green to yellow-orange, Mean Hue drops and Red increases relative to Green, letting simple color models separate the classes."*
- **Cells 11–12 (Section 6 — Grouped Train/Validation Split)**:
  - *What the code does*: Collects unique `guava_id` sets for `train` (`71` groups across `99` images) and `validation` (`25` groups across `51` images) and asserts `len(train_groups & val_groups) == 0`.
  - *Observed output*: `Train images: 99 | unique groups: 71`, `Validation images: 51 | unique groups: 25`, `Overlapping groups: 0`.
  - *How to explain it*: *"Grouping by perceptual hash ensures multiple photos of the same guava never appear in both training and validation."*

---

## Page 4: Notebook Cells 13–19 (Training, Evaluation, Errors & Conclusion)

- **Cells 13–14 (Section 7 — Model Training)**:
  - *What the code does*: Loads `outputs/curve.csv` and `outputs/curve_wb.csv` and plots MobileNetV2 training vs validation accuracy and loss curves across epochs (WB Off vs WB On).
  - *How to explain it*: *"We freeze MobileNetV2's pretrained layers and train only the 3-class head with early stopping so it doesn't overfit our 99 training images."*
- **Cells 15–16 (Section 8 — Evaluation)**:
  - *What the code does*: Displays `outputs/comparison.csv`, `outputs/per_class.csv` (rounded to 3 decimals), and the 2×3 confusion matrix grid `outputs/figures/confusion_validation.png`.
  - *How to explain it*: *"Across all 51 validation images, MobileNetV2 (WB Off) and WB-On SVM/Random Forest reach 100%, while WB-Off baselines and WB-On CNN score 98.0% (1 error)."*
- **Cells 17–18 (Section 9 — Error Analysis)**:
  - *What the code does*: Filters `outputs/predictions.csv` for `MobileNetV2 (WB Off)` on validation, prints `pd.crosstab(actual, predicted)` and lists any misclassified filepaths.
  - *Observed output*: `MobileNetV2 (WB Off) validation errors: 0/51` (diagonal `17, 17, 17`; `Empty DataFrame` for errors).
  - *How to explain it*: *"MobileNetV2 without white balance made zero errors on the 51 held-out images; on WB On and WB-Off baselines, the single error occurred between adjacent stages (`semi-ripe` vs `ripe`)."*
- **Cell 19 (Section 10 — Conclusion)**:
  - *What it summarizes*: Working strictly with the 150-image dataset, chroma masking + perceptual-hash grouped splitting enables accurate classification across all three models, with adjacent `semi-ripe` transitions being the hardest boundary.

---

## Page 5: Quick Commands Reference

```sh
cd guava_ai

# Rebuild data & models from scratch
.venv/bin/python src/inventory.py
.venv/bin/python src/split.py
.venv/bin/python src/preprocess.py
.venv/bin/python src/baselines.py
.venv/bin/python src/cnn.py
.venv/bin/python src/evaluate.py

# Re-execute notebook top-to-bottom
.venv/bin/python -m nbconvert --to notebook --execute --ExecutePreprocessor.kernel_name=guava_venv --inplace notebooks/exploration.ipynb

# Run local demos
.venv/bin/python -m streamlit run app.py --server.address localhost
.venv/bin/python src/gradcam.py data/images/ripe/AK-R1_01.jpg
```
