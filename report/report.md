# AmroodCheck: Guava Ripeness Classification Report

## 1. Dataset & Label Definition
- **Dataset**: 150 user-collected guava images (`amrood_images/`, 50 images per class across `Unripe `, `Semi-ripe`, and `Ripe`), standardized into `data/images/{unripe,semi-ripe,ripe}/` and indexed in [data/dataset.csv](../data/dataset.csv) and [data/dataset_inventory.csv](../data/dataset_inventory.csv). No public dataset was used.
- **Classes**: `0` (`unripe`, 50 images), `1` (`semi-ripe`, 50 images), `2` (`ripe`, 50 images).
- **Resolutions & Corrupt Files**: `0` corrupt files. After EXIF orientation normalization: `(4000, 3000)`: 79 images, `(3000, 4000)`: 40 images, `(1600, 1200)`: 26 images, `(1280, 960)`: 5 images.
- **Perceptual-Hash Grouping & Split**: 64-bit pHash analysis found `150/150` unique exact hashes and `96` connected-component groups at Hamming distance <= 6 (`19` multi-image groups). Splitting with `StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)` on `guava_id` produced **99 training images** (`33` per class, `71` groups; 66.0%) and **51 held-out validation images** (`17` per class, `25` groups; 34.0%) with **0 overlapping groups**.

## 2. Method
- **Preprocessing (`src/preprocess.py`)**: EXIF orientation fix (`exif_transpose`), optional border-pixel median white balance, bilinear padding to `224x224`, and a chroma-based foreground mask (`chroma > 18` excluding pure-white letterbox padding, selecting the largest central connected component and filling holes) so vignetted white paper corners and edge artifacts are ignored.
- **Color Baselines (`src/baselines.py`)**: 13 foreground features (`mean` and `std` of `R, G, B, H, S, V` plus `dark_fraction` where `V < 80`) extracted with white balance Off and On. `SVC` (`C in {1, 10}`) and `RandomForestClassifier` (`n_estimators=80`, `max_depth in {5, None}`) were tuned on `train` only using 3-fold `GroupKFold` over `guava_id`.
- **CNN (`src/cnn.py`)**: Pretrained `MobileNetV2` with frozen convolutional backbone (`model.features.requires_grad_(False)`) and a 3-class linear head (`model.classifier[1]`), trained on original + lightly augmented `train` images (`Adam`, `lr=0.001`, early stopping patience `5` on `validation`).

## 3. Results (Held-Out Validation Split, N = 51)
From [outputs/comparison.csv](../outputs/comparison.csv) and [outputs/per_class.csv](../outputs/per_class.csv):

| Model | White Balance | Images | Accuracy | Macro F1 |
| --- | --- | ---: | ---: | ---: |
| SVM (`C=1`) | Off | 51 | 98.0% | 0.980 |
| Random Forest (`max_depth=5`) | Off | 51 | 98.0% | 0.980 |
| MobileNetV2 CNN | Off | 51 | **100.0%** | **1.000** |
| SVM (`C=1`) | On | 51 | **100.0%** | **1.000** |
| Random Forest (`max_depth=5`) | On | 51 | **100.0%** | **1.000** |
| MobileNetV2 CNN | On | 51 | 98.0% | 0.980 |

- **Per-class breakdown**:
  - Without white balance, `SVM` and `Random Forest` each misclassified 1 `semi-ripe` image as `ripe` (`semi-ripe` recall `0.941`, `ripe` precision `0.944`), while `MobileNetV2` achieved `1.000` precision/recall/F1 on all three classes.
  - With white balance enabled, `SVM` and `Random Forest` reached `1.000` across all three classes, while `MobileNetV2` misclassified 1 `ripe` image as `semi-ripe` (`ripe` recall `0.941`, `semi-ripe` precision `0.944`).

## 4. Explainability, Apps & iPhone 8 Client
- **Grad-CAM (`src/gradcam.py`)**: Computes Grad-CAM on `MobileNetV2` `features[-1]`, matching `predict.py` softmax probabilities and raising an explicit `RuntimeError` if gradients or activations are zero/missing.
- **Streamlit (`app.py`) & FastAPI (`server.py`)**: Local web UI (`SVM`, `Random Forest`, `MobileNetV2`, white balance toggle, MobileNetV2-only Grad-CAM) and FastAPI endpoints (`GET /health`, `POST /predict`).
- **iOS 16 App (`ios/AmroodCheck`)**: Standalone SwiftUI app targeting iOS 16.0 (iPhone portrait, `375x667`), bundling Core ML `AmroodCheckCNN.mlpackage`, `AmroodCheckCNN_WB.mlpackage`, and `AmroodCheckBaselines.json` (`SVM` and `Random Forest`) so all models + Grad-CAM run 100% locally on the iPhone with no Mac server required, alongside persistent `HistoryStore`, locked-before-analysis Test Set Mode, and Reduce-Motion-aware Figma slice animations. Verified with `xcodebuild` for both `iphonesimulator` and `iphoneos` (`** BUILD SUCCEEDED **`); physical iPhone 8 signing and on-device launch remain manual steps in Xcode.

## 5. Limitations
1. **Small sample size & single capture environment**: All 150 images (`99` train, `51` validation) come from controlled plain-paper photos; generalization to cluttered outdoor/market backgrounds is **UNVERIFIED**.
2. **Additional separate test set**: Because all 150 user photos were assigned to the 65/35 grouped train/validation split, `data/own/` contains no additional unseen test photos (`UNVERIFIED`).
3. **Uncalibrated confidence**: Softmax scores are not calibrated probabilities and should not be treated as calibrated certainty.
4. **Validation used for early stopping**: MobileNetV2 checkpoint selection monitored the 51-image validation split, so a separate third test split is needed for unbiased final CNN evaluation.

## My contribution

