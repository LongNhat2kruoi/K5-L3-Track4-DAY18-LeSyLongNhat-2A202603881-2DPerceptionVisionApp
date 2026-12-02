"""Create a static example of the exact prediction used by the Streamlit app."""
from pathlib import Path
import sys

import torch
from PIL import Image, ImageDraw, ImageFont
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import CLASSES, read_split
from model import build_model

LABELS = {"metal": "Lon / kim loai", "paper": "Giay", "plastic": "Nhua"}

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(ROOT / "models/recycle_mobilenet_v3_small.pt", map_location=device, weights_only=True)
    model = build_model().to(device)
    model.load_state_dict(state["state_dict"])
    model.eval()
    transform = transforms.Compose([transforms.Resize((160, 160)), transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    row = next(r for r in read_split() if r["split"] == "test" and r["label"] == "metal")
    image = Image.open(ROOT / row["path"]).convert("RGB")
    with torch.no_grad():
        probs = model(transform(image).unsqueeze(0).to(device)).softmax(1)[0].cpu().tolist()
    pred = CLASSES[max(range(len(probs)), key=probs.__getitem__)]

    canvas = Image.new("RGB", (1040, 600), "#f5f8f6")
    draw = ImageDraw.Draw(canvas)
    try:
        title = ImageFont.truetype("arial.ttf", 34)
        large = ImageFont.truetype("arial.ttf", 30)
        regular = ImageFont.truetype("arial.ttf", 22)
    except OSError:
        title = large = regular = ImageFont.load_default()
    draw.rounded_rectangle((30, 25, 1010, 575), radius=24, fill="white", outline="#dce7e0", width=2)
    draw.text((65, 50), "Recycle Sorter | Example prediction", fill="#173d2b", font=title)
    image.thumbnail((440, 410))
    canvas.paste(image, (70 + (440-image.width)//2, 125 + (410-image.height)//2))
    draw.text((570, 145), "Prediction", fill="#68756d", font=regular)
    draw.text((570, 185), LABELS[pred], fill="#147d49", font=large)
    draw.text((570, 240), f"Confidence: {probs[CLASSES.index(pred)]:.1%}", fill="#24352b", font=regular)
    draw.text((570, 315), "Class scores", fill="#68756d", font=regular)
    for i, cls in enumerate(CLASSES):
        y = 365 + i * 55
        draw.text((570, y), LABELS[cls], fill="#24352b", font=regular)
        draw.rounded_rectangle((730, y+4, 955, y+28), radius=9, fill="#e6eee9")
        draw.rounded_rectangle((730, y+4, 730+int(225*probs[i]), y+28), radius=9, fill="#2a9d63")
        draw.text((965, y), f"{probs[i]:.0%}", fill="#24352b", font=regular)
    canvas.save(ROOT / "docs/demo.png")
    print(f"Demo uses held-out test image {row['path']}; true={row['label']}, predicted={pred} ({max(probs):.3f})")

if __name__ == "__main__":
    main()
