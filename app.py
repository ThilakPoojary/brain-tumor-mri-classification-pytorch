import streamlit as st
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
import time

# ── Page Config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="NeuroScan AI",
    page_icon="🧠",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Mono:wght@300;400;500&display=swap');

/* ── Base ── */
html, body, [class*="css"] {
    font-family: 'DM Mono', monospace;
    background-color: #0a0e1a;
    color: #e2e8f0;
}

.stApp {
    background: #0a0e1a;
}

/* ── Header ── */
.hero-title {
    font-family: 'Syne', sans-serif;
    font-size: 3.2rem;
    font-weight: 800;
    letter-spacing: -1px;
    background: linear-gradient(135deg, #60a5fa 0%, #a78bfa 50%, #f472b6 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    line-height: 1.1;
    margin-bottom: 0;
}

.hero-sub {
    font-family: 'DM Mono', monospace;
    font-size: 0.78rem;
    color: #475569;
    letter-spacing: 3px;
    text-transform: uppercase;
    margin-top: 6px;
    margin-bottom: 32px;
}

/* ── Divider ── */
.thin-line {
    border: none;
    border-top: 1px solid #1e293b;
    margin: 28px 0;
}

/* ── Stat Cards ── */
.stat-row {
    display: flex;
    gap: 12px;
    margin: 20px 0;
}

.stat-card {
    flex: 1;
    background: #111827;
    border: 1px solid #1e293b;
    border-radius: 12px;
    padding: 16px 18px;
    text-align: center;
}

.stat-value {
    font-family: 'Syne', sans-serif;
    font-size: 1.6rem;
    font-weight: 700;
    color: #60a5fa;
    display: block;
}

.stat-label {
    font-size: 0.68rem;
    color: #475569;
    text-transform: uppercase;
    letter-spacing: 2px;
    display: block;
    margin-top: 2px;
}

/* ── Upload Zone ── */
.upload-hint {
    font-size: 0.72rem;
    color: #334155;
    text-align: center;
    margin-top: 8px;
    letter-spacing: 1px;
    text-transform: uppercase;
}

/* ── Result Box ── */
.result-box {
    background: #111827;
    border: 1px solid #1e3a5f;
    border-left: 4px solid #60a5fa;
    border-radius: 12px;
    padding: 24px 28px;
    margin-top: 20px;
}

.result-label {
    font-size: 0.68rem;
    color: #475569;
    letter-spacing: 3px;
    text-transform: uppercase;
}

.result-class {
    font-family: 'Syne', sans-serif;
    font-size: 2rem;
    font-weight: 700;
    color: #f8fafc;
    margin: 6px 0 2px 0;
}

.result-conf {
    font-size: 0.8rem;
    color: #60a5fa;
    font-weight: 500;
}

.no-tumor { border-left-color: #34d399; }
.no-tumor .result-class { color: #34d399; }
.no-tumor .result-conf { color: #34d399; }

.tumor { border-left-color: #f87171; }
.tumor .result-class { color: #f87171; }
.tumor .result-conf { color: #f87171; }

/* ── Bar Chart ── */
.prob-row {
    margin: 10px 0;
}

.prob-label-row {
    display: flex;
    justify-content: space-between;
    font-size: 0.72rem;
    color: #94a3b8;
    margin-bottom: 4px;
}

.prob-bar-bg {
    background: #1e293b;
    border-radius: 4px;
    height: 8px;
    width: 100%;
    overflow: hidden;
}

.prob-bar-fill {
    height: 100%;
    border-radius: 4px;
    transition: width 0.8s ease;
}

/* ── Warning Banner ── */
.warn-box {
    background: #1c1407;
    border: 1px solid #78350f;
    border-radius: 10px;
    padding: 14px 18px;
    font-size: 0.74rem;
    color: #fbbf24;
    margin-top: 18px;
    letter-spacing: 0.5px;
}

/* ── Footer ── */
.footer {
    text-align: center;
    font-size: 0.65rem;
    color: #1e293b;
    margin-top: 60px;
    letter-spacing: 2px;
    text-transform: uppercase;
}

/* ── Streamlit overrides ── */
.stFileUploader > div {
    background: #111827 !important;
    border: 1.5px dashed #1e3a5f !important;
    border-radius: 14px !important;
    transition: border-color 0.2s;
}
.stFileUploader > div:hover {
    border-color: #60a5fa !important;
}
.stFileUploader label { display: none; }

section[data-testid="stFileUploadDropzone"] {
    background: #111827 !important;
}

div[data-testid="stImage"] img {
    border-radius: 12px;
    border: 1px solid #1e293b;
}

.stSpinner > div { border-top-color: #60a5fa !important; }

/* Hide Streamlit chrome */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding-top: 2.5rem; padding-bottom: 2rem; max-width: 720px; }
</style>
""", unsafe_allow_html=True)

# ── CNN Model ──────────────────────────────────────────────────────────────────
class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        self.conv_layer = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
        )
        self.fc_layer = nn.Sequential(
            nn.Linear(15 * 15 * 256, 256),
            nn.ReLU(),
            nn.Linear(256, 4),
        )

    def forward(self, x):
        x = self.conv_layer(x)
        x = x.view(x.size(0), -1)
        x = self.fc_layer(x)
        return x

# ── Class Info ─────────────────────────────────────────────────────────────────
CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]

CLASS_META = {
    "glioma": {
        "display": "Glioma",
        "desc": "Tumors that arise from glial cells in the brain or spine.",
        "color": "#f87171",
        "bar": "#f87171",
        "box_class": "tumor",
    },
    "meningioma": {
        "display": "Meningioma",
        "desc": "Tumors that form on the membranes (meninges) surrounding the brain and spinal cord.",
        "color": "#fb923c",
        "bar": "#fb923c",
        "box_class": "tumor",
    },
    "notumor": {
        "display": "No Tumor",
        "desc": "No tumor detected in the MRI scan.",
        "color": "#34d399",
        "bar": "#34d399",
        "box_class": "no-tumor",
    },
    "pituitary": {
        "display": "Pituitary Tumor",
        "desc": "Tumors that develop in the pituitary gland at the base of the brain.",
        "color": "#a78bfa",
        "bar": "#a78bfa",
        "box_class": "tumor",
    },
}

# ── Model Loader ───────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CNN().to(device)
    try:
        model.load_state_dict(torch.load("best_model.pth", map_location=device))
        model.eval()
        return model, device, True
    except FileNotFoundError:
        return model, device, False

# ── Transform ──────────────────────────────────────────────────────────────────
transform = transforms.Compose([
    transforms.Resize((254, 254)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,)),
])

# ── Predict ────────────────────────────────────────────────────────────────────
def predict(image: Image.Image, model, device):
    if image.mode != "RGB":
        image = image.convert("RGB")
    tensor = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1).squeeze().cpu().numpy()
    pred_idx = int(np.argmax(probs))
    return CLASS_NAMES[pred_idx], probs

# ── UI ─────────────────────────────────────────────────────────────────────────

# Header
st.markdown('<div class="hero-title">NeuroScan AI</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-sub">Brain Tumor MRI Classification · Deep Learning</div>', unsafe_allow_html=True)
st.markdown('<hr class="thin-line">', unsafe_allow_html=True)

# Stats
st.markdown("""
<div class="stat-row">
    <div class="stat-card">
        <span class="stat-value">91.4%</span>
        <span class="stat-label">Test Accuracy</span>
    </div>
    <div class="stat-card">
        <span class="stat-value">4</span>
        <span class="stat-label">Classes</span>
    </div>
    <div class="stat-card">
        <span class="stat-value">5 600</span>
        <span class="stat-label">Training Images</span>
    </div>
    <div class="stat-card">
        <span class="stat-value">CNN</span>
        <span class="stat-label">Architecture</span>
    </div>
</div>
""", unsafe_allow_html=True)

st.markdown('<hr class="thin-line">', unsafe_allow_html=True)

# Load model
model, device, model_loaded = load_model()

if not model_loaded:
    st.error("⚠️  `best_model.pth` not found. Place the model weights file in the same directory as `app.py` and restart.")

# Upload
st.markdown("**Upload MRI Scan**")
uploaded_file = st.file_uploader(
    "Upload MRI",
    type=["jpg", "jpeg", "png"],
    label_visibility="collapsed",
)
st.markdown('<div class="upload-hint">JPG · JPEG · PNG — Brain MRI scans only</div>', unsafe_allow_html=True)

if uploaded_file and model_loaded:
    image = Image.open(uploaded_file)

    col1, col2 = st.columns([1, 1], gap="medium")

    with col1:
        st.image(image, caption="Uploaded MRI", use_container_width=True)

    with col2:
        with st.spinner("Analysing scan…"):
            time.sleep(0.4)  # slight pause for UX
            pred_class, probs = predict(image, model, device)

        meta = CLASS_META[pred_class]
        conf = float(np.max(probs)) * 100

        st.markdown(f"""
        <div class="result-box {meta['box_class']}">
            <span class="result-label">Prediction</span>
            <div class="result-class">{meta['display']}</div>
            <div class="result-conf">Confidence · {conf:.1f}%</div>
            <div style="margin-top:10px; font-size:0.74rem; color:#64748b; line-height:1.5;">
                {meta['desc']}
            </div>
        </div>
        """, unsafe_allow_html=True)

    # Probability breakdown
    st.markdown('<hr class="thin-line">', unsafe_allow_html=True)
    st.markdown("**Class Probabilities**")

    for cls, prob in sorted(zip(CLASS_NAMES, probs), key=lambda x: -x[1]):
        m = CLASS_META[cls]
        pct = prob * 100
        st.markdown(f"""
        <div class="prob-row">
            <div class="prob-label-row">
                <span>{m['display']}</span>
                <span style="color:{m['color']}">{pct:.1f}%</span>
            </div>
            <div class="prob-bar-bg">
                <div class="prob-bar-fill" style="width:{pct}%; background:{m['bar']};"></div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    # Disclaimer
    st.markdown("""
    <div class="warn-box">
        ⚠ &nbsp; This tool is for <strong>research and educational purposes only</strong>.
        It is not a certified medical device and must not be used as a substitute
        for professional medical diagnosis or advice.
    </div>
    """, unsafe_allow_html=True)

elif not uploaded_file:
    st.markdown("""
    <div style="text-align:center; padding:48px 0 24px 0; color:#1e293b;">
        <div style="font-size:3rem;">🧠</div>
        <div style="font-size:0.75rem; letter-spacing:2px; text-transform:uppercase; margin-top:12px;">
            Awaiting scan upload
        </div>
    </div>
    """, unsafe_allow_html=True)

# Footer
st.markdown('<div class="footer">NeuroScan AI · CNN · PyTorch · Streamlit</div>', unsafe_allow_html=True)