"""Build notebooks/exploration.ipynb in a clear, step-by-step style (modeled on lab3.ipynb)."""

from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
nb = nbf.v4.new_notebook()
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip()))


def code(src):
    cells.append(nbf.v4.new_code_cell(src.strip()))


md("""
# AmroodCheck — Guava Ripeness Exploration & Modeling

This notebook explores our 150-image guava dataset (`50` unripe, `50` semi-ripe, `50` ripe) and compares three models: SVM, Random Forest, and MobileNetV2. Each section follows a simple, step-by-step workflow so every line is easy to read and explain.
""")

md("""
## 1. Load the dataset
We load the neat dataset table `data/dataset.csv`, which contains all 150 images along with their class labels, perceptual-hash group IDs, split assignments, and extracted color features. Checking `df.isnull().sum()` confirms there are no missing values in the table.
""")

code("""
%matplotlib inline
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image, ImageOps

ROOT = Path("..").resolve()
df = pd.read_csv(ROOT / "data/dataset.csv")
print("Dataset shape:", df.shape)
print("\\nMissing values (first 10 columns):\\n", df.isnull().sum().head(10))
df[["filename", "filepath", "guava_id", "label", "label_name", "width", "height", "split"]].head()
""")

md("""
## 2. Inspect & Class Balance
Here we count how many images belong to each class (`unripe`, `semi-ripe`, `ripe`) and each split (`train` vs `validation`). All three classes start with exactly 50 images, and the grouped split puts roughly 65% into training and 35% into held-out validation.
""")

code("""
print(pd.crosstab(df["split"], df["label_name"], margins=True))

fig, ax = plt.subplots(figsize=(7, 3.5))
sns.countplot(data=df, x="label_name", hue="split", order=["unripe", "semi-ripe", "ripe"], ax=ax)
ax.set_title("Class Balance by Split (150 Images Total)")
ax.set_xlabel("Ripeness Class")
ax.set_ylabel("Image Count")
plt.tight_layout()
plt.show()
""")

md("""
## 3. Sample Images
We display three random training photos from each ripeness stage (`unripe`, `semi-ripe`, `ripe`). Notice that the guavas sit on white paper, often with soft shadows or darker corners from room lighting.
""")

code("""
train_df = df.query("split == 'train'")
fig, axes = plt.subplots(3, 3, figsize=(8, 8))
for r_idx, cls in enumerate(["unripe", "semi-ripe", "ripe"]):
    samples = train_df[train_df["label_name"] == cls].sample(3, random_state=42)
    for c_idx, row in enumerate(samples.itertuples()):
        with Image.open(ROOT / row.filepath) as im:
            axes[r_idx, c_idx].imshow(ImageOps.exif_transpose(im).convert("RGB"))
        axes[r_idx, c_idx].set_title(f"{cls} ({row.filename})", fontsize=9)
        axes[r_idx, c_idx].axis("off")
plt.tight_layout()
plt.show()
""")

md("""
## 4. Preprocessing & Foreground Masks
Before training, `src/preprocess.py` fixes EXIF orientation, optionally applies border-pixel white balance, pads to 224x224, and segments the guava from the paper background. We use a chroma-based mask (`chroma > 18`) and central-component selection so shaded paper corners or fingers at the edge are ignored.
""")

code("""
import sys
sys.path.insert(0, str(ROOT / "src"))
from preprocess import prepare

fig, axes = plt.subplots(3, 4, figsize=(10, 7))
for r_idx, cls in enumerate(["unripe", "semi-ripe", "ripe"]):
    samples = train_df[train_df["label_name"] == cls].sample(2, random_state=42)
    for c_idx, row in enumerate(samples.itertuples()):
        with Image.open(ROOT / row.filepath) as im:
            axes[r_idx, 2 * c_idx].imshow(ImageOps.exif_transpose(im).convert("RGB"))
        axes[r_idx, 2 * c_idx].set_title(f"{cls} original", fontsize=9)
        masked, mask = prepare(ROOT / row.filepath, white_balance=True)
        axes[r_idx, 2 * c_idx + 1].imshow(masked)
        axes[r_idx, 2 * c_idx + 1].set_title(f"WB + mask ({mask.mean():.0%})", fontsize=9)
for ax in axes.flat:
    ax.axis("off")
plt.tight_layout()
plt.show()
""")

md("""
## 5. Color Features
For SVM and Random Forest, we extract 13 foreground color features: mean and standard deviation of `R, G, B, H, S, V`, plus `dark_fraction` (`V < 80`). Plotting `R_mean` against `G_mean` and comparing `H_mean` across classes shows a steady shift from green toward yellow-orange as guavas ripen.
""")

code("""
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
sns.scatterplot(data=train_df, x="G_mean", y="R_mean", hue="label_name",
                hue_order=["unripe", "semi-ripe", "ripe"], ax=axes[0])
axes[0].set_title("Training Set: R_mean vs G_mean (WB Off)")

sns.boxplot(data=train_df, x="label_name", y="H_mean",
            order=["unripe", "semi-ripe", "ripe"], ax=axes[1])
axes[1].set_title("Training Set: Mean Hue by Class (WB Off)")
plt.tight_layout()
plt.show()
""")

md("""
## 6. Grouped Train/Validation Split
Some photos of the same guava look visually similar, which can cause data leakage if one view lands in training and another lands in validation. We compute 64-bit perceptual hashes (`guava_id` connected components with Hamming distance <= 6) and split with `StratifiedGroupKFold(n_splits=3)`, verifying zero group overlap.
""")

code("""
train_groups = set(df.loc[df["split"] == "train", "guava_id"])
val_groups = set(df.loc[df["split"] == "validation", "guava_id"])

print("Train images:", (df["split"] == "train").sum(), "| unique groups:", len(train_groups))
print("Validation images:", (df["split"] == "validation").sum(), "| unique groups:", len(val_groups))
print("Overlapping groups:", len(train_groups & val_groups))
assert len(train_groups & val_groups) == 0
""")

md("""
## 7. Model Training
We train SVM and Random Forest on the 13 color features using 3-fold `GroupKFold` cross-validation on `train` only, and train a 3-class linear head on top of a frozen `MobileNetV2` backbone. Plotting the MobileNetV2 training curves shows how accuracy and loss change across epochs with white balance off and on.
""")

code("""
curve = pd.read_csv(ROOT / "outputs/curve.csv")
curve_wb = pd.read_csv(ROOT / "outputs/curve_wb.csv")

fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
axes[0].plot(curve["epoch"], curve["train_acc"], label="train (WB Off)")
axes[0].plot(curve["epoch"], curve["val_acc"], label="val (WB Off)")
axes[0].plot(curve_wb["epoch"], curve_wb["val_acc"], "--", label="val (WB On)")
axes[0].set_title("MobileNetV2 Accuracy")
axes[0].set_xlabel("Epoch")
axes[0].legend()

axes[1].plot(curve["epoch"], curve["train_loss"], label="train (WB Off)")
axes[1].plot(curve["epoch"], curve["val_loss"], label="val (WB Off)")
axes[1].plot(curve_wb["epoch"], curve_wb["val_loss"], "--", label="val (WB On)")
axes[1].set_title("MobileNetV2 Loss")
axes[1].set_xlabel("Epoch")
axes[1].legend()
plt.tight_layout()
plt.show()
""")

md("""
## 8. Evaluation
We load `outputs/comparison.csv` and `outputs/per_class.csv` to compare all three models (white balance off and on) on the held-out validation split. The confusion matrices show per-class mistakes across `unripe`, `semi-ripe`, and `ripe`.
""")

code("""
comp = pd.read_csv(ROOT / "outputs/comparison.csv")
per_cls = pd.read_csv(ROOT / "outputs/per_class.csv")
print("=== Summary Comparison ===")
display(comp)
print("\\n=== Per-Class Precision / Recall / F1 ===")
display(per_cls.round(3))

fig, ax = plt.subplots(figsize=(11, 6.5))
ax.imshow(Image.open(ROOT / "outputs/figures/confusion_validation.png"))
ax.set_title("Held-Out Validation Confusion Matrices (All 3 Models, WB Off & On)")
ax.axis("off")
plt.tight_layout()
plt.show()
""")

md("""
## 9. Error Analysis
We inspect `outputs/predictions.csv` on the held-out validation split to see which specific images were misclassified and why. Most confusions occur between adjacent ripeness stages (`semi-ripe` vs `unripe` or `ripe`) where skin color transitions gradually.
""")

code("""
preds = pd.read_csv(ROOT / "outputs/predictions.csv")
cnn_val = preds.query("split == 'validation' and model == 'cnn' and white_balance == False").copy()
label_map = {0: "unripe", 1: "semi-ripe", 2: "ripe"}
cnn_val["actual_name"] = cnn_val["actual"].map(label_map)
cnn_val["predicted_name"] = cnn_val["predicted"].map(label_map)
errors = cnn_val[cnn_val["actual"] != cnn_val["predicted"]]
print(f"MobileNetV2 (WB Off) validation errors: {len(errors)}/{len(cnn_val)}")
print(pd.crosstab(cnn_val["actual_name"], cnn_val["predicted_name"], margins=True))
errors[["filepath", "actual_name", "predicted_name"]].head(10)
""")

md("""
## 10. Conclusion
Working exclusively with our 150-image dataset (`50` per class), grouped perceptual-hash splitting keeps near-similar angles from leaking across splits. Foreground chroma masking cleanly isolates each guava from shaded paper backgrounds, allowing both color baselines and MobileNetV2 to learn ripeness cues, while adjacent `semi-ripe` transitions remain the main source of error.
""")

nb["cells"] = cells
out_path = ROOT / "notebooks/exploration.ipynb"
out_path.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, out_path)
print("Wrote", out_path)
