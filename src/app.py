from pathlib import Path
import sys

import streamlit as st
import torch
from PIL import Image
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import CLASSES, build_model

MODEL_PATH = ROOT / "models/recycle_mobilenet_v3_small.pt"
LABEL_VI = {"metal": "Lon / kim loại", "paper": "Giấy", "plastic": "Nhựa"}


@st.cache_resource
def load_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=True)
    model = build_model().to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, device


st.set_page_config(page_title="Phân loại rác tái chế", page_icon="♻️", layout="centered")
st.title("♻️ Phân loại rác tái chế")
st.write("Tải ảnh một vật thể lên để phân loại thành giấy, nhựa hoặc lon/kim loại.")
st.caption("Mô hình học từ ảnh TrashNet chụp trên nền sáng; hãy xem kết quả như gợi ý, không phải quyết định xử lý rác tự động.")
file = st.file_uploader("Chọn ảnh", type=["jpg", "jpeg", "png"])
if file:
    image = Image.open(file).convert("RGB")
    st.image(image, caption="Ảnh đầu vào", use_container_width=True)
    model, device = load_model()
    transform = transforms.Compose([transforms.Resize((160, 160)), transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    with torch.no_grad():
        probabilities = model(transform(image).unsqueeze(0).to(device)).softmax(1)[0].cpu()
    best = int(probabilities.argmax())
    st.subheader(LABEL_VI[CLASSES[best]])
    st.metric("Độ tin cậy của dự đoán", f"{probabilities[best].item():.1%}")
    st.bar_chart({LABEL_VI[c]: float(probabilities[i]) for i, c in enumerate(CLASSES)})
