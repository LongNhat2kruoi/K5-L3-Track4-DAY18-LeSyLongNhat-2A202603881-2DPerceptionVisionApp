from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from data import CLASSES, ROOT, read_split
from model import build_model

OUT = ROOT / "models"
LOG = ROOT / "docs/train-log.csv"
SEED = 18


class WasteDataset(Dataset):
    def __init__(self, rows, transform):
        self.rows = rows
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        image = Image.open(ROOT / row["path"]).convert("RGB")
        return self.transform(image), CLASSES.index(row["label"])


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = read_split()
    normalize = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    train_tf = transforms.Compose([
        transforms.Resize((160, 160)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(12),
        transforms.ColorJitter(brightness=0.18, contrast=0.18, saturation=0.12),
        transforms.ToTensor(), normalize,
    ])
    eval_tf = transforms.Compose([transforms.Resize((160, 160)), transforms.ToTensor(), normalize])
    train_rows = [r for r in rows if r["split"] == "train"]
    val_rows = [r for r in rows if r["split"] == "val"]
    train_loader = DataLoader(WasteDataset(train_rows, train_tf), batch_size=32, shuffle=True, num_workers=0)
    val_loader = DataLoader(WasteDataset(val_rows, eval_tf), batch_size=64, shuffle=False, num_workers=0)

    model = build_model(pretrained=True).to(device)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=0.001, weight_decay=0.0005)
    criterion = nn.CrossEntropyLoss()
    OUT.mkdir(exist_ok=True)
    LOG.parent.mkdir(exist_ok=True)
    start = time.time()
    best_val = 0.0
    log_rows = []
    for epoch in range(1, 9):
        model.train()
        total_loss = correct = seen = 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(1) == labels).sum().item()
            seen += labels.size(0)
        model.eval()
        val_correct = val_seen = 0
        with torch.no_grad():
            for images, labels in val_loader:
                logits = model(images.to(device))
                val_correct += (logits.argmax(1).cpu() == labels).sum().item()
                val_seen += labels.size(0)
        val_acc = val_correct / val_seen
        record = {"epoch": epoch, "train_loss": total_loss / seen, "train_accuracy": correct / seen,
                  "val_accuracy": val_acc, "elapsed_seconds": round(time.time() - start, 1)}
        log_rows.append(record)
        print(f"epoch {epoch}/8 loss={record['train_loss']:.4f} train_acc={record['train_accuracy']:.3f} val_acc={val_acc:.3f}", flush=True)
        if val_acc > best_val:
            best_val = val_acc
            torch.save({"state_dict": model.state_dict(), "classes": CLASSES, "image_size": 160,
                        "seed": SEED, "best_val_accuracy": best_val}, OUT / "recycle_mobilenet_v3_small.pt")
    import csv
    with LOG.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=log_rows[0].keys())
        writer.writeheader()
        writer.writerows(log_rows)
    (OUT / "config.json").write_text(json.dumps({"model": "MobileNetV3-Small", "pretrained": "ImageNet1K_V1",
        "classes": CLASSES, "image_size": 160, "epochs": 8, "batch_size": 32, "optimizer": "AdamW",
        "learning_rate": 0.001, "seed": SEED, "device": str(device),
        "train_images": len(train_rows), "validation_images": len(val_rows),
        "test_images_held_out": sum(r["split"] == "test" for r in rows),
        "own_photos_in_train": sum(r.get("source", "trashnet") != "trashnet" for r in train_rows)},
        indent=2), encoding="utf-8")
    print(f"Saved best val checkpoint ({best_val:.3f}) to models/recycle_mobilenet_v3_small.pt")


if __name__ == "__main__":
    main()
