### Guava Dataset (150 User-Collected Images) and Neat CSV Schema

- **Dataset**: Strictly the 150 user-provided guava images from `amrood_images/` (50 per class: `Unripe `, `Semi-ripe`, `Ripe`), copied into `data/images/{unripe,semi-ripe,ripe}/` with standardized filenames (`AK-U1_01.jpg`–`AK-U50_01.jpg`, `AK-S1_01.jpg`–`AK-S50_01.jpg`, `AK-R1_01.jpg`–`AK-R50_01.jpg`). No public dataset is used in training or evaluation.
- **Inventory**: `data/dataset_inventory.csv` logs all 150 images (dimensions, EXIF-corrected orientation, border brightness/std, 64-bit perceptual hash `phash_hex`, and connected-component group `guava_id`).
- **Working Neat CSV**: `data/dataset.csv` holds the 150 images split ~65/35 (`train` / `validation`, grouped by `guava_id` with zero group overlap) plus the 26 extracted foreground color features (13 without white balance, 13 with border-based white balance `_wb`).

| Column | Meaning |
| --- | --- |
| `filename` | Standardized filename (`AK-U1_01.jpg`, etc.). |
| `filepath` | Image path relative to `guava_ai/` (`data/images/...` or `data/own/...`). |
| `original_filename` | Original UUID filename in `amrood_images/`. |
| `source` | `own` for the 150 user images; `own_extra` for any additional test photos added to `data/own/`. |
| `guava_id` | `G-NNN` connected-component group of 64-bit perceptual hashes (Hamming distance <= 6), or uppercase fruit ID for `data/own/`. |
| `label` | Integer class: `0` (`unripe`), `1` (`semi-ripe`), `2` (`ripe`). |
| `label_name` | Human-readable class: `unripe`, `semi-ripe`, or `ripe`. |
| `width`, `height` | Image dimensions after EXIF orientation normalization. |
| `split` | `train` (~65%) or `validation` (~35%), grouped by `guava_id` with zero overlap; `test` reserved for any extra `data/own/` photos. |
| `{R,G,B,H,S,V}_mean` | Mean of each channel over foreground guava pixels (0–255 scale). |
| `{R,G,B,H,S,V}_std` | Standard deviation of each foreground channel (0–255 scale). |
| `dark_fraction` | Fraction of foreground pixels with `V < 80` (0 to 1). |
| `*_wb` | Same 13 features computed after border-pixel white balance and remasking. |

To rebuild from scratch, run `.venv/bin/python src/inventory.py`, `.venv/bin/python src/split.py`, and `.venv/bin/python src/baselines.py`.
