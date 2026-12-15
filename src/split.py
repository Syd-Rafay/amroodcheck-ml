"""Create grouped ~65/35 train/validation split using perceptual-hash groups on the 150-image dataset.

Run with: .venv/bin/python src/split.py
"""

import re
from pathlib import Path

import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
INVENTORY = ROOT / "data/dataset_inventory.csv"
TABLE = ROOT / "data/dataset.csv"
CLASSES = [("Unripe", 0, "unripe"), ("Semi-ripe", 1, "semi-ripe"), ("Ripe", 2, "ripe")]


def main():
    inv = pd.read_csv(INVENTORY).sort_values("filepath").reset_index(drop=True)

    # Grouped ~65/35 (66.7/33.3) stratified split by perceptual-hash group ID (zero overlap).
    splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
    train_idx, val_idx = next(splitter.split(inv, inv["label"], groups=inv["guava_id"]))

    split_col = pd.Series("train", index=inv.index)
    split_col.iloc[val_idx] = "validation"

    df = pd.DataFrame({
        "filename": inv["filename"],
        "filepath": inv["filepath"],
        "original_filename": inv["original_filename"],
        "source": "own",
        "guava_id": inv["guava_id"],
        "label": inv["label"].astype(int),
        "label_name": inv["label_name"],
        "width": inv["width"].astype(int),
        "height": inv["height"].astype(int),
        "split": split_col,
    })

    train_groups = set(df.loc[df["split"] == "train", "guava_id"])
    val_groups = set(df.loc[df["split"] == "validation", "guava_id"])
    overlap = train_groups & val_groups
    assert len(overlap) == 0, f"Group overlap detected: {overlap}"
    print(f"Group overlap check: {len(overlap)} overlapping groups (PASS)")

    # Append any extra held-out own photos placed in data/own/ (strictly test-only)
    own_dir = ROOT / "data/own"
    if own_dir.is_dir():
        for path in sorted(own_dir.iterdir()):
            if path.name.startswith(".") or not path.is_file():
                continue
            match = re.fullmatch(r"([A-Z]+-([USR])\d+)_\d+\.(?:jpe?g|png|heic|heif)", path.name, re.I)
            if not match:
                print(f"Skipped unmatched extra photo filename: {path.name}")
                continue
            try:
                with Image.open(path) as im:
                    im.load()
                    w, h = im.size
            except (OSError, ValueError) as error:
                print(f"Skipped unreadable extra photo: {path.name}: {error}")
                continue
            label = "USR".index(match[2].upper())
            df.loc[len(df)] = {
                "filename": path.name,
                "filepath": path.relative_to(ROOT).as_posix(),
                "original_filename": path.name,
                "source": "own_extra",
                "guava_id": match[1].upper(),
                "label": label,
                "label_name": CLASSES[label][2],
                "width": w,
                "height": h,
                "split": "test",
            }

    df.to_csv(TABLE, index=False)
    print("\nSplit summary (rows & unique guava_id groups):")
    print(df.groupby("split")["guava_id"].agg(["size", "nunique"]))
    print("\nClass distribution by split:")
    print(pd.crosstab(df["split"], df["label_name"], margins=True))


if __name__ == "__main__":
    main()
