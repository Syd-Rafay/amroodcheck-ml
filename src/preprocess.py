"""Prepare a square 224x224 RGB image and foreground guava mask.

Run directly to save a 5-images-per-class mask verification figure:
    .venv/bin/python src/preprocess.py
"""

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage

try:
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    pass

ROOT = Path(__file__).resolve().parents[1]


def _foreground_mask(rgb: np.ndarray) -> np.ndarray:
    """Segment guava foreground from neutral light-grey/white paper and vignetting."""
    r, g, b = rgb[:, :, 0].astype(np.int16), rgb[:, :, 1].astype(np.int16), rgb[:, :, 2].astype(np.int16)
    max_c = np.maximum(np.maximum(r, g), b)
    min_c = np.minimum(np.minimum(r, g), b)
    chroma = max_c - min_c

    # Exclude pure-white padding and neutral grey/shaded paper (low chroma).
    # Keep colored guava pixels; interior dark spots/speckles are restored by binary_fill_holes.
    not_padding = min_c < 242
    mask = not_padding & (chroma > 18)

    mask = ndimage.binary_opening(mask, structure=np.ones((3, 3)))
    mask = ndimage.binary_closing(mask, structure=np.ones((5, 5)))
    blobs, count = ndimage.label(mask)
    if not count:
        mask = not_padding & (chroma > 10)
        blobs, count = ndimage.label(mask)
        if not count:
            mask = not_padding
            blobs, count = ndimage.label(mask)
            if not count:
                raise ValueError("No foreground found in image")

    # Prefer the largest component that overlaps the central 50% region (avoids corner hands/artifacts).
    areas = np.bincount(blobs.ravel())[1:]
    center_labels = set(np.unique(blobs[56:168, 56:168])) - {0}
    candidates = [lbl for lbl in center_labels if areas[lbl - 1] >= 150]
    if candidates:
        chosen = max(candidates, key=lambda lbl: int(areas[lbl - 1]))
    else:
        chosen = int(areas.argmax()) + 1
    mask = ndimage.binary_fill_holes(blobs == chosen)
    return mask


def prepare(path: Path | str, white_balance: bool = False) -> tuple[Image.Image, np.ndarray]:
    """Load image, fix EXIF orientation, optionally white-balance from border, pad to 224x224, and mask."""
    with Image.open(path) as original:
        image = ImageOps.exif_transpose(original).convert("RGB")
    if white_balance:
        pixels = np.asarray(image, dtype=np.float32)
        border = np.concatenate([pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1]])
        reference = np.maximum(np.median(border, axis=0), 1.0)
        image = Image.fromarray(np.uint8(np.clip(pixels * (255.0 / reference), 0.0, 255.0)))

    image = ImageOps.pad(image, (224, 224), method=Image.Resampling.BILINEAR, color="white")
    rgb = np.asarray(image)
    mask = _foreground_mask(rgb)
    masked_rgb = np.where(mask[:, :, None], rgb, 255)
    return Image.fromarray(masked_rgb), mask


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    import pandas as pd

    data = pd.read_csv(ROOT / "data/dataset.csv").query("split == 'train'")
    # Show 5 images per class: original, mask, and WB + masked input
    fig, axes = plt.subplots(3, 10, figsize=(20, 6.5))
    for label, group in data.groupby("label"):
        sample_rows = list(group.sample(5, random_state=42).itertuples())
        for i, row in enumerate(sample_rows):
            path = ROOT / row.filepath
            masked_img, mask = prepare(path, white_balance=True)
            with Image.open(path) as orig:
                orig_rgb = ImageOps.exif_transpose(orig).convert("RGB")
            axes[label, 2 * i].imshow(orig_rgb)
            axes[label, 2 * i].set_title(f"{row.label_name} #{i+1}", fontsize=8)
            axes[label, 2 * i + 1].imshow(masked_img)
            axes[label, 2 * i + 1].set_title(f"WB+mask ({mask.mean():.0%})", fontsize=8)
    for ax in axes.flat:
        ax.axis("off")
    fig.tight_layout()
    out_fig = ROOT / "outputs/figures/preprocessing.png"
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fig, dpi=150)
    plt.close(fig)
    print(f"Saved preprocessing verification figure (5 images/class) to {out_fig.relative_to(ROOT)}")
