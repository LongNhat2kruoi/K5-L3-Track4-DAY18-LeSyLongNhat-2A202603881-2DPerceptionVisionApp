from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from data import CLASSES, ROOT, read_split
from model import build_model

MODEL_PATH = ROOT / "models/recycle_mobilenet_v3_small.pt"


class WasteDataset(Dataset):
    def __init__(self, rows):
        self.rows = rows
        self.transform = transforms.Compose([transforms.Resize((160, 160)), transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

    def __len__(self): return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        return self.transform(Image.open(ROOT / row["path"]).convert("RGB")), CLASSES.index(row["label"]), idx


def main():
    rows = [r for r in read_split() if r["split"] == "test"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=True)
    model = build_model().to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    loader = DataLoader(WasteDataset(rows), batch_size=64, shuffle=False, num_workers=0)
    y_true, y_pred = [], []
    errors = []
    with torch.no_grad():
        for images, labels, indices in loader:
            probs = model(images.to(device)).softmax(dim=1).cpu().numpy()
            preds = probs.argmax(1)
            y_true.extend(labels.numpy().tolist())
            y_pred.extend(preds.tolist())
            for local, (truth, pred) in enumerate(zip(labels.tolist(), preds.tolist())):
                if truth != pred:
                    errors.append((rows[indices[local].item()], CLASSES[pred], float(probs[local][pred])))
    accuracy = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    cm = confusion_matrix(y_true, y_pred, labels=range(len(CLASSES)))
    report = classification_report(y_true, y_pred, labels=range(len(CLASSES)), target_names=CLASSES, digits=4, zero_division=0)
    out = ROOT / "docs/test-metrics.txt"
    out.parent.mkdir(exist_ok=True)
    out.write_text(f"TrashNet three-class held-out test\nImages: {len(rows)}\nAccuracy: {accuracy:.4f}\nMacro-F1: {macro_f1:.4f}\n"
                   f"Classes (label order): {', '.join(CLASSES)}\nConfusion matrix (rows=true, columns=predicted):\n{cm}\n\n{report}\n",
                   encoding="utf-8")
    error_dir = ROOT / "docs/test-errors"
    error_dir.mkdir(parents=True, exist_ok=True)
    for old_image in error_dir.glob("error-*.jpg"):
        old_image.unlink()
    for idx, (row, pred, confidence) in enumerate(errors[:12], 1):
        image = Image.open(ROOT / row["path"]).convert("RGB")
        image.thumbnail((300, 220))
        canvas = Image.new("RGB", (320, 265), "white")
        canvas.paste(image, ((320-image.width)//2, 8))
        draw = ImageDraw.Draw(canvas)
        draw.text((8, 235), f"True: {row['label']} | Pred: {pred} ({confidence:.2f})", fill="black")
        canvas.save(error_dir / f"error-{idx:02d}.jpg", quality=90)
    # Keep the report's contact sheet reproducible whenever metrics are rerun.
    if errors:
        thumbs = []
        for image_path in sorted(error_dir.glob("error-*.jpg")):
            thumb = Image.open(image_path).convert("RGB")
            thumb.thumbnail((240, 200))
            tile = Image.new("RGB", (260, 240), "white")
            tile.paste(thumb, ((260-thumb.width)//2, 4))
            thumbs.append(tile)
        cols = 4
        sheet = Image.new("RGB", (260*cols, 240*((len(thumbs)+cols-1)//cols)), "#dddddd")
        for i, thumb in enumerate(thumbs):
            sheet.paste(thumb, ((i % cols)*260, (i // cols)*240))
        sheet.save(error_dir / "contact-sheet.jpg", quality=90)
    (ROOT / "docs/test-errors/summary.json").write_text(json.dumps({"test_images": len(rows), "errors": len(errors),
        "shown": min(12, len(errors)), "accuracy": accuracy, "macro_f1": macro_f1}, indent=2), encoding="utf-8")
    print(out.read_text(encoding="utf-8"))
    print(f"Actual errors: {len(errors)}; saved up to {min(12, len(errors))} examples in docs/test-errors/")


if __name__ == "__main__":
    main()
