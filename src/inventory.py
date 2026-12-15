"""Inventory the 150-image user guava dataset (amrood_images/): counts, sizes, corrupt files, backgrounds, and pHashes.

Run with: .venv/bin/python src/inventory.py
"""

import csv
import random
import shutil
from collections import Counter
from pathlib import Path

import imagehash
import numpy as np
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[1]
SOURCE_IMAGES = ROOT.parent / "amrood_images"
IMAGES_DIR = ROOT / "data/images"
INVENTORY_PATH = ROOT / "data/dataset_inventory.csv"

# Mapping: source folder name -> (label, label_name, stage_code)
CLASS_MAP = {
    "Unripe ": (0, "unripe", "U"),
    "Unripe": (0, "unripe", "U"),
    "Semi-ripe": (1, "semi-ripe", "S"),
    "Ripe": (2, "ripe", "R"),
}
CLASSES = [("Unripe", 0, "unripe"), ("Semi-ripe", 1, "semi-ripe"), ("Ripe", 2, "ripe")]


def border_stats(img_rgb: Image.Image) -> tuple[float, float]:
    """Return (mean_brightness, std_dev) of a 10% border strip around the image."""
    arr = np.asarray(img_rgb.resize((224, 224)), dtype=np.float32)
    h, w, _ = arr.shape
    m = max(1, int(0.10 * min(h, w)))
    top = arr[:m, :, :].reshape(-1, 3)
    bot = arr[-m:, :, :].reshape(-1, 3)
    left = arr[m:-m, :m, :].reshape(-1, 3)
    right = arr[m:-m, -m:, :].reshape(-1, 3)
    border = np.concatenate([top, bot, left, right], axis=0)
    return float(border.mean()), float(border.std())


def group_hashes(hashes: list[int], max_dist: int = 6) -> list[str]:
    """Group 64-bit perceptual hashes by connected components (Hamming distance <= max_dist)."""
    n = len(hashes)
    parent = list(range(n))

    def root(i: int) -> int:
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        hi = hashes[i]
        for j in range(i):
            if (hi ^ hashes[j]).bit_count() <= max_dist:
                ri, rj = root(i), root(j)
                if ri != rj:
                    parent[ri] = rj

    roots = {}
    groups = []
    for i in range(n):
        r = root(i)
        if r not in roots:
            roots[r] = f"G-{len(roots) + 1:03d}"
        groups.append(roots[r])
    return groups


def main():
    if not SOURCE_IMAGES.is_dir():
        raise FileNotFoundError(f"Missing source images directory: {SOURCE_IMAGES}")

    if IMAGES_DIR.exists():
        shutil.rmtree(IMAGES_DIR)

    records = []
    corrupt = []
    size_counts = Counter()
    class_counts = Counter()

    for cls_dir in sorted(SOURCE_IMAGES.iterdir()):
        if not cls_dir.is_dir() or cls_dir.name not in CLASS_MAP:
            continue
        label, label_name, code = CLASS_MAP[cls_dir.name]
        out_cls_dir = IMAGES_DIR / label_name
        out_cls_dir.mkdir(parents=True, exist_ok=True)

        files = sorted(p for p in cls_dir.iterdir() if p.is_file() and not p.name.startswith("."))
        for idx, src_path in enumerate(files, start=1):
            try:
                with Image.open(src_path) as im:
                    im.load()
                    im_rgb = ImageOps.exif_transpose(im).convert("RGB")
                    w, h = im_rgb.size
                    phash_int = int(str(imagehash.phash(im_rgb)), 16)
                    b_mean, b_std = border_stats(im_rgb)
            except (OSError, ValueError) as err:
                corrupt.append((src_path.name, str(err)))
                continue

            new_name = f"AK-{code}{idx}_01.jpg"
            dst_path = out_cls_dir / new_name
            shutil.copy2(src_path, dst_path)

            size_counts[(w, h)] += 1
            class_counts[label_name] += 1
            records.append({
                "filename": new_name,
                "filepath": dst_path.relative_to(ROOT).as_posix(),
                "original_filename": src_path.name,
                "label": label,
                "label_name": label_name,
                "width": w,
                "height": h,
                "phash_hex": f"{phash_int:016x}",
                "phash_int": phash_int,
                "border_mean": round(b_mean, 2),
                "border_std": round(b_std, 2),
            })

    hashes = [r["phash_int"] for r in records]
    groups = group_hashes(hashes, max_dist=6)
    for r, g in zip(records, groups):
        r["guava_id"] = g

    group_sizes = Counter(groups)
    multi_groups = sum(1 for c in group_sizes.values() if c > 1)
    exact_dups = len(records) - len(set(r["phash_hex"] for r in records))

    INVENTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "filename", "filepath", "original_filename", "label", "label_name",
        "guava_id", "width", "height", "phash_hex", "border_mean", "border_std",
    ]
    with INVENTORY_PATH.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)

    print(f"Total readable images (own dataset only): {len(records)}")
    print(f"Corrupt/unreadable files: {len(corrupt)}")
    print("\nCounts by class:")
    for _, label, name in CLASSES:
        print(f"  {label} ({name}): {class_counts[name]}")

    print("\nImage sizes (width, height after EXIF transpose):")
    for sz, cnt in size_counts.most_common():
        print(f"  {sz}: {cnt}")

    b_means = [r["border_mean"] for r in records]
    b_stds = [r["border_std"] for r in records]
    plain_count = sum(1 for s in b_stds if s < 25.0)
    print(
        f"\nBackground (10% border strip): mean={np.mean(b_means):.1f}, std={np.mean(b_stds):.1f} "
        f"(border_std < 25 in {plain_count}/{len(records)} images)"
    )

    print("\nPerceptual hash analysis (64-bit pHash):")
    print(f"  Unique exact pHashes: {len(records) - exact_dups}/{len(records)} (exact collisions: {exact_dups})")
    print(f"  Connected-component groups (Hamming <= 6): {len(group_sizes)} groups ({multi_groups} groups with >1 image)")

    rng = random.Random(42)
    grid = Image.new("RGB", (720, 576), "white")
    draw = ImageDraw.Draw(grid)
    for _, label, name in CLASSES:
        cls_recs = [r for r in records if r["label_name"] == name]
        for col, rec in enumerate(rng.sample(cls_recs, min(3, len(cls_recs)))):
            x, y = col * 240, label * 192
            with Image.open(ROOT / rec["filepath"]) as im:
                thumb = ImageOps.exif_transpose(im).convert("RGB")
                thumb.thumbnail((232, 166))
                grid.paste(thumb, (x + (240 - thumb.width) // 2, y))
            draw.text((x + 4, y + 170), f"{name}: {rec['filename']}", fill="black")

    fig_path = ROOT / "outputs/figures/inventory_samples.png"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    grid.save(fig_path)
    print(f"\nSaved inventory CSV to {INVENTORY_PATH.relative_to(ROOT)}")
    print(f"Saved sample grid to {fig_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
