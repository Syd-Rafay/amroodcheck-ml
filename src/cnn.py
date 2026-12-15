"""Train only the MobileNetV2 3-class head with a frozen backbone."""

import random

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import transforms as T
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

from preprocess import ROOT, prepare

NORMALIZE = T.Compose([T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
AUGMENT = T.Compose([
    T.RandomRotation(8, fill=(255, 255, 255)),
    T.RandomHorizontalFlip(),
    T.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.008),
])


def network(pretrained: bool = False) -> nn.Module:
    weights = MobileNet_V2_Weights.DEFAULT if pretrained else None
    model = mobilenet_v2(weights=weights)
    model.features.requires_grad_(False)
    model.classifier[1] = nn.Linear(model.last_channel, 3)
    return model.eval()


@torch.no_grad()
def encode(model: nn.Module, rows: pd.DataFrame, wb: bool, augment: bool = False) -> torch.Tensor:
    batches = []
    for start in range(0, len(rows), 16):
        batch = []
        for path in rows["filepath"].iloc[start:start + 16]:
            image, _ = prepare(ROOT / path, white_balance=wb)
            batch.append(NORMALIZE(AUGMENT(image) if augment else image))
        batches.append(model.features(torch.stack(batch)).mean((2, 3)))
    return torch.cat(batches)


def train(data: pd.DataFrame, wb: bool, smoke: bool = False):
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    model = network(pretrained=True)
    train_rows = data.query("split == 'train'")
    val = data.query("split == 'validation'")
    if smoke:
        train_rows = train_rows.groupby("label").head(2)
        val = val.groupby("label").head(1)

    # One original and one seeded augmented view per training image. Never augment validation.
    x = torch.cat([encode(model, train_rows, wb), encode(model, train_rows, wb, augment=True)])
    y = torch.LongTensor(train_rows["label"].tolist()).repeat(2)
    vx, vy = encode(model, val, wb), torch.LongTensor(val["label"].tolist())

    loader = DataLoader(TensorDataset(x, y), batch_size=32, shuffle=True)
    optimizer = torch.optim.Adam(model.classifier.parameters(), lr=0.001)
    loss_fn = nn.CrossEntropyLoss()
    suffix = "_wb" if wb else ""
    history = []
    best, stale = -1.0, 0
    for epoch in range(1, 2 if smoke else 31):
        model.classifier.train()
        for batch, labels in loader:
            optimizer.zero_grad()
            loss_fn(model.classifier(batch), labels).backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            a, b = model.classifier(x), model.classifier(vx)
            score = (b.argmax(1) == vy).float().mean().item()
            history.append([
                epoch,
                loss_fn(a, y).item(),
                loss_fn(b, vy).item(),
                (a.argmax(1) == y).float().mean().item(),
                score,
            ])
        if score > best:
            best, stale = score, 0
            if not smoke:
                out_model = ROOT / f"outputs/models/cnn{suffix}.pt"
                out_model.parent.mkdir(parents=True, exist_ok=True)
                torch.save(model.state_dict(), out_model)
        else:
            stale += 1
        if stale == 5:
            break

    print(f"{'smoke' if smoke else 'full'} | WB={wb} | epochs={epoch} | best_val_acc={best:.4f}")
    if not smoke:
        import matplotlib.pyplot as plt

        log = pd.DataFrame(history, columns=["epoch", "train_loss", "val_loss", "train_acc", "val_acc"]).set_index("epoch")
        log.to_csv(ROOT / f"outputs/curve{suffix}.csv")
        fig, axes = plt.subplots(1, 2, figsize=(8, 3))
        log[["train_loss", "val_loss"]].plot(ax=axes[0])
        log[["train_acc", "val_acc"]].plot(ax=axes[1])
        fig.tight_layout()
        fig.savefig(ROOT / f"outputs/figures/curve{suffix}.png", dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.hub.set_dir(str(ROOT / "data/processed/torch"))
    data = pd.read_csv(ROOT / "data/dataset.csv")
    train(data, wb=False, smoke=True)
    for wb in [False, True]:
        train(data, wb=wb)
