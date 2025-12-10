import streamlit as st
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import os

# ======================================================
# 預設頁面設定
# ======================================================
st.set_page_config(page_title="Face Mask Detection", layout="centered")
st.title("😷 Face Mask Detection Demo")
st.write("Upload an image OR choose one of the sample images below.")

# ======================================================
# 讀取模型
# ======================================================
@st.cache_resource
def load_model():
    model = models.mobilenet_v2(weights=None)
    num_ftrs = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(num_ftrs, 2)

    model.load_state_dict(torch.load("face_mask_model.pth", map_location="cpu"))
    model.eval()
    return model

model = load_model()

# ======================================================
# Transform
# ======================================================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

CLASSES = ["with_mask", "without_mask"]

# ======================================================
# 預測函式
# ======================================================
def predict(img):
    img_tensor = transform(img).unsqueeze(0)
    with torch.no_grad():
        outputs = model(img_tensor)
        _, predicted = torch.max(outputs, 1)
        prob = torch.softmax(outputs, dim=1)[0][predicted].item()
    return CLASSES[predicted], prob

# ======================================================
# 左/右佈局
# ======================================================
col1, col2 = st.columns(2)

# ======================================================
# 左邊：範例圖片
# ======================================================
with col1:
    st.subheader("Sample Images")
    
    sample_mask_path = "samples/sample_mask.jpg"
    sample_nomask_path = "samples/sample_no_mask.jpg"

    if os.path.exists(sample_mask_path):
        if st.button("Use sample: With Mask"):
            st.session_state["img"] = sample_mask_path

    if os.path.exists(sample_nomask_path):
        if st.button("Use sample: Without Mask"):
            st.session_state["img"] = sample_nomask_path

# ======================================================
# 右邊：上傳圖片
# ======================================================
with col2:
    uploaded = st.file_uploader("Upload your image", type=["jpg", "jpeg", "png"])
    if uploaded:
        st.session_state["img"] = uploaded

# ======================================================
# 顯示預測
# ======================================================
if "img" in st.session_state:
    st.subheader("Selected Image")
    
    if isinstance(st.session_state["img"], str):
        img = Image.open(st.session_state["img"])
    else:
        img = Image.open(st.session_state["img"])

    st.image(img, width=300)

    label, prob = predict(img)

    st.subheader("Prediction Result")
    st.write(f"### 👉 **{label.upper()}**")
    st.write(f"Confidence: **{prob*100:.2f}%**")
