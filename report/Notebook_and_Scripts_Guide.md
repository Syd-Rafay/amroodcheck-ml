# AmroodCheck — Simple Guide to the Notebook & Helper Scripts

This guide explains **in simple words** how the helper Python scripts in `src/` prepare the data and models, and how `notebooks/exploration.ipynb` walks through the results step by step.

---

## Part 1: What Happens *Before* the Notebook (In `src/`)

In `lab3.ipynb`, everything started from one ready-made CSV file. Because our guava dataset started as **three separate image folders** (`Unripe `, `Semi-ripe`, `Ripe`), we used small Python scripts in `src/` to turn those folders into one neat CSV (`data/dataset.csv`) and train the models first.

### 1. Turning 3 Folders into One Table (`src/inventory.py`)
`src/inventory.py` reads all 150 photos from `amrood_images/`, checks that none are broken, and assigns each folder an integer class (`0`, `1`, `2`):

```python
# src/inventory.py (lines 19-24)
CLASS_MAP = {
    "Unripe ": (0, "unripe", "U"),
    "Unripe": (0, "unripe", "U"),
    "Semi-ripe": (1, "semi-ripe", "S"),
    "Ripe": (2, "ripe", "R"),
}
```

- **Why not `LabelEncoder`?** `LabelEncoder` sorts alphabetically (`Ripe=0, Semi-ripe=1, Unripe=2`), whereas `CLASS_MAP` keeps the natural order (`0=unripe, 1=semi-ripe, 2=ripe`).
- It also computes a **64-bit perceptual hash** (`imagehash.phash`) for each image so visually similar angles of the same guava share the same `guava_id` (`G-001` to `G-096`), and saves everything into `data/dataset_inventory.csv`.

---

### 2. Splitting into Train & Validation (`src/split.py`)
`src/split.py` reads `data/dataset_inventory.csv` and splits the 150 photos into **99 training** (`33` per class) and **51 validation** (`17` per class):

```python
# src/split.py (lines 20-25)
splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
train_idx, val_idx = next(splitter.split(inv, inv["label"], groups=inv["guava_id"]))

split_col = pd.Series("train", index=inv.index)
split_col.iloc[val_idx] = "validation"
```

- **In simple words:** `StratifiedGroupKFold` keeps all classes balanced *and* guarantees that no `guava_id` group appears in both `train` and `validation` (`assert len(overlap) == 0`).
- It saves the combined table to `data/dataset.csv`.

---

### 3. Cleaning Each Photo (`src/preprocess.py`)
Before any model sees a photo, `prepare()` fixes sideways rotation, optionally adjusts white balance from the border paper, pads to `224×224`, and removes the white/grey paper background:

```python
# src/preprocess.py (lines 29-31)
not_padding = min_c < 242
mask = not_padding & (chroma > 18)
```

- **In simple words:** Colored guava skin has `chroma > 18` (red, green, and blue differ), while white/grey shaded paper corners have low chroma (`R ≈ G ≈ B`). Keeping only the largest colored blob near the center turns the paper background pure white.

---

### 4. Adding Color Columns & Training SVM / Random Forest (`src/baselines.py`)
`src/baselines.py` measures 13 color statistics over the masked guava pixels (`R, G, B, H, S, V` mean and std, plus `dark_fraction`) and adds them as new columns in `data/dataset.csv`:

```python
# src/baselines.py (lines 17-29)
def features(path: Path, wb: bool) -> np.ndarray:
    image, mask = prepare(path, white_balance=wb)
    pixels = np.column_stack((np.asarray(image)[mask], np.asarray(image.convert("HSV"))[mask]))
    return np.r_[pixels.mean(axis=0), pixels.std(axis=0), (pixels[:, 5] < 80).mean()]

# In fit_models():
data[columns] = np.array([features(ROOT / path, wb) for path in data["filepath"]])
train = data.query("split == 'train'")
```

- **In simple words:** It turns each image into 13 numbers (twice: white balance Off and On), trains an `SVC` and `RandomForestClassifier` on `train` only, and saves the updated `data/dataset.csv` and `.joblib` models in `outputs/models/`.

---

### 5. Training MobileNetV2 (`src/cnn.py`)
`src/cnn.py` loads a pretrained `MobileNetV2`, freezes its image-feature layers, and replaces only the final 3-class layer:

```python
# src/cnn.py (lines 22-27)
def network(pretrained: bool = False) -> nn.Module:
    weights = MobileNet_V2_Weights.DEFAULT if pretrained else None
    model = mobilenet_v2(weights=weights)
    model.features.requires_grad_(False)
    model.classifier[1] = nn.Linear(model.last_channel, 3)
    return model.eval()
```

- **In simple words:** Because 99 training images is small, freezing `model.features` stops the network from memorizing noise while the 3-class linear head learns guava ripeness. It saves `cnn.pt`, `cnn_wb.pt`, and epoch logs (`outputs/curve.csv`, `outputs/curve_wb.csv`).

---

### 6. Evaluating All Models (`src/evaluate.py`)
`src/evaluate.py` tests all 3 models (both white balance Off and On) on the 51 held-out `validation` images and writes:
- `outputs/comparison.csv` (overall accuracy and macro-F1)
- `outputs/per_class.csv` (precision, recall, F1 per class)
- `outputs/predictions.csv` (every single validation image's true vs predicted class)
- `outputs/figures/confusion_validation.png` (confusion matrix grid)

---

## Part 2: Inside `notebooks/exploration.ipynb` (Cell by Cell)

Because the `src/` scripts already created `data/dataset.csv` and the `outputs/` files, the notebook stays clean and walks through 10 simple sections:

| Notebook Section | Cells | What It Does in Simple Words | Where the Data Comes From |
| --- | --- | --- | --- |
| **1. Load the dataset** | Cells 01–02 | Loads `data/dataset.csv`, prints shape `(150, 36)`, checks `isnull().sum()` (`0` missing), shows first 5 rows. | Built by `inventory.py` + `split.py` + `baselines.py` |
| **2. Inspect & Class Balance** | Cells 03–04 | Prints `pd.crosstab(split, label_name)` (`33/33/33` train, `17/17/17` val) and draws a bar chart. | `data/dataset.csv` |
| **3. Sample Images** | Cells 05–06 | Picks 3 random training photos per class and shows them in a 3×3 grid. | `data/images/` |
| **4. Preprocessing & Masks** | Cells 07–08 | Calls `prepare()` from `src/preprocess.py` to show original photos next to masked `224×224` inputs. | Imports `src/preprocess.py` |
| **5. Color Features** | Cells 09–10 | Plots `R_mean` vs `G_mean` and `H_mean` boxplots to show green → yellow color shift. | Color columns in `data/dataset.csv` |
| **6. Grouped Split Check** | Cells 11–12 | Verifies `train` (`71` groups) and `validation` (`25` groups) have `0` overlapping `guava_id`s. | `guava_id` & `split` from `src/split.py` |
| **7. Model Training** | Cells 13–14 | Plots MobileNetV2 accuracy and loss over epochs (WB Off vs WB On). | `outputs/curve.csv` & `curve_wb.csv` from `src/cnn.py` |
| **8. Evaluation** | Cells 15–16 | Displays the accuracy/F1 table (`98%–100%`) and the 6 confusion matrices. | `outputs/comparison.csv`, `per_class.csv`, `confusion_validation.png` from `src/evaluate.py` |
| **9. Error Analysis** | Cells 17–18 | Checks `MobileNetV2 (WB Off)` validation predictions and confirms `0/51` errors (`17, 17, 17` diagonal). | `outputs/predictions.csv` from `src/evaluate.py` |
| **10. Conclusion** | Cell 19 | Summarizes why chroma masking + grouped splitting worked and notes `semi-ripe` is the closest boundary. | Summary of observed results |
