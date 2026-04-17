import streamlit as st
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image, ImageOps
from streamlit_drawable_canvas import st_canvas

# ========= YOUR MODEL CLASS (from Colab training) =========
class NeuralNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.linear_relu_stack = nn.Sequential(
            nn.Linear(28*28, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, 10)
        )

    def forward(self, x):
        x = self.flatten(x)
        logits = self.linear_relu_stack(x)
        return logits

# ========= LOAD MODEL (from Colab download) =========
@st.cache_resource
def load_model():
    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = NeuralNetwork()
        # Downloaded from Colab/Drive to this folder
        try:
            state = torch.load("mnist_mlp_full.pth", map_location=device, weights_only=True)
            model.load_state_dict(state)
        except Exception:
            # Fallback for checkpoints saved as full objects (trusted source only)
            if hasattr(torch.serialization, "safe_globals"):
                with torch.serialization.safe_globals([NeuralNetwork]):
                    state = torch.load("mnist_mlp_full.pth", map_location=device, weights_only=False)
            else:
                torch.serialization.add_safe_globals({"NeuralNetwork": NeuralNetwork})
                state = torch.load("mnist_mlp_full.pth", map_location=device, weights_only=False)
            if isinstance(state, dict) and "state_dict" in state:
                model.load_state_dict(state["state_dict"])
            elif isinstance(state, dict):
                model.load_state_dict(state)
            else:
                model = state
        model.to(device)
        model.eval()
        return model, device
    except FileNotFoundError:
        st.error("❌ mnist_mlp_full.pth not found! Download it to this folder.")
        st.stop()
    except Exception as e:
        st.error(f"❌ Model load error: {e}. Check class matches Colab!")
        st.stop()

model, device = load_model()

def preprocess_canvas_image(image_data, invert=False):
    img = Image.fromarray(image_data.astype("uint8"), mode="RGBA")
    img = ImageOps.grayscale(img)
    if invert:
        img = ImageOps.invert(img)

    # Center the digit on a 28x28 canvas (MNIST-style)
    arr = np.array(img)
    mask = arr > 10
    if mask.any():
        coords = np.column_stack(np.where(mask))
        y0, x0 = coords.min(axis=0)
        y1, x1 = coords.max(axis=0) + 1
        digit = img.crop((x0, y0, x1, y1))
        w, h = digit.size
        scale = 20.0 / max(w, h)
        new_size = (max(1, int(w * scale)), max(1, int(h * scale)))
        digit = digit.resize(new_size, Image.BILINEAR)
        canvas = Image.new("L", (28, 28), 0)
        offset = ((28 - new_size[0]) // 2, (28 - new_size[1]) // 2)
        canvas.paste(digit, offset)
        img = canvas
    else:
        img = img.resize((28, 28), Image.BILINEAR)

    return np.array(img)

# ========= STREAMLIT UI =========
st.set_page_config(page_title="MNIST Digit Predictor", page_icon="🧠", layout="wide")
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Sora:wght@400;600;700&display=swap');
    @import url('https://fonts.googleapis.com/css2?family=Material+Symbols+Rounded:opsz,wght,FILL,GRAD@24,500,1,0');

    html, body, [class*="css"], .stApp {
        font-family: 'Sora', sans-serif;
    }

    .stApp {
        background:
            radial-gradient(900px circle at 10% 10%, rgba(45, 110, 200, 0.35), transparent 45%),
            radial-gradient(700px circle at 85% 15%, rgba(85, 170, 255, 0.25), transparent 45%),
            linear-gradient(180deg, #0a1322 0%, #0c182b 45%, #0b1220 100%);
        color: #e7f0ff;
    }

    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0c172a 0%, #0a1322 100%);
    }

    .block-container {
        padding-top: 2.5rem;
        padding-bottom: 2.5rem;
    }

    h1, h2, h3 {
        color: #f3f7ff;
        letter-spacing: 0.2px;
    }

    p, label, span, div, input, textarea {
        color: #d7e6ff;
    }

    .card {
        background: linear-gradient(135deg, rgba(16, 28, 48, 0.92), rgba(12, 22, 38, 0.95));
        border: 1px solid rgba(90, 130, 190, 0.28);
        border-radius: 16px;
        padding: 16px 18px;
        box-shadow: 0 12px 32px rgba(5, 12, 24, 0.45);
    }

    .stImage > img {
        border-radius: 12px;
        border: 1px solid rgba(110, 160, 220, 0.25);
    }

    .stButton button, .stDownloadButton button {
        background: linear-gradient(135deg, #2e74e5, #6ec9ff);
        color: #081426;
        border: 1px solid rgba(58, 123, 213, 0.4);
        border-radius: 12px;
        padding: 0.55rem 1.1rem;
        font-weight: 600;
    }

    .stProgress > div > div > div {
        background: linear-gradient(90deg, #3a7bd5, #8fd3ff);
    }

    .hero {
        background: linear-gradient(120deg, rgba(46, 116, 229, 0.28), rgba(110, 201, 255, 0.2));
        border: 1px solid rgba(90, 140, 210, 0.28);
        border-radius: 18px;
        padding: 18px 20px;
        margin-bottom: 1rem;
    }

    .material-symbols-rounded {
        font-variation-settings: 'FILL' 1, 'wght' 500, 'GRAD' 0, 'opsz' 24;
        vertical-align: -4px;
        margin-right: 6px;
        color: #9ecbff;
    }

    .canvas-toolbar {
        background: rgba(12, 22, 38, 0.9) !important;
        border: 1px solid rgba(90, 140, 210, 0.25) !important;
        border-radius: 10px !important;
        padding: 4px 6px !important;
    }

    .canvas-toolbar button {
        background: transparent !important;
        color: #e7f0ff !important;
        border-radius: 8px !important;
    }

    .canvas-toolbar button:hover {
        background: rgba(110, 201, 255, 0.15) !important;
    }

    .canvas-toolbar svg {
        fill: #ffffff !important;
        stroke: #ffffff !important;
    }

    .canvas-toolbar svg path, .canvas-toolbar svg rect, .canvas-toolbar svg circle {
        fill: #ffffff !important;
        stroke: #ffffff !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)
st.markdown(
    """
    <div class="hero">
        <h1><span class="material-symbols-rounded">neurology</span>MNIST Digit Studio</h1>
        <p>Draw a digit and get an instant prediction with a PyTorch model.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("### Controls")
    stroke_width = st.slider("Stroke width", min_value=4, max_value=24, value=12, step=1)
    invert_colors = st.checkbox("Invert colors", value=False)
    show_distribution = st.toggle("Show class probabilities", value=True)
    if st.button("Clear canvas"):
        st.session_state["mnist_canvas"] = None
        st.rerun()

    st.markdown("---")
    st.markdown("#### Tips")
    st.caption("Draw a single digit, centered and large for best accuracy.")

col1, col2 = st.columns([1.2, 1])

with col1:
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.subheader("✍️ Draw")
    canvas_result = st_canvas(
        fill_color="rgba(0, 0, 0, 1)",
        stroke_width=stroke_width,
        stroke_color="#FFFFFF",
        background_color="#000000",
        height=300,
        width=300,
        drawing_mode="freedraw",
        key="mnist_canvas",
    )
    st.markdown("</div>", unsafe_allow_html=True)

if canvas_result.image_data is not None:
    result = preprocess_canvas_image(canvas_result.image_data, invert=invert_colors)
    with col1:
        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.subheader("🧩 28x28 Preview")
        st.image(result, caption="Normalized input", clamp=True)
        st.markdown("</div>", unsafe_allow_html=True)
    
    with col2:
        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.subheader("🤖 Prediction")
        
        # Preprocess (exact MNIST transforms)
        img = result.astype(np.float32) / 255.0
        if invert_colors:
            img = 1.0 - img
        
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.1307,), std=(0.3081,))
        ])
        input_tensor = transform(img).unsqueeze(0).to(device)
        
        # Inference
        with torch.no_grad():
            logits = model(input_tensor)
            pred = torch.argmax(logits, dim=1).item()
            probs = torch.softmax(logits, dim=1)[0]
        probs_cpu = probs.detach().cpu()

        st.success(f"**{pred}**")
        st.caption(f"Confidence: {probs_cpu[pred].item()*100:.1f}%")
        
        # Confidence bar
        st.progress(float(probs_cpu[pred].item()))
        if show_distribution:
            topk = torch.topk(probs_cpu, 3)
            top_df = {
                "Digit": [int(i) for i in topk.indices.tolist()],
                "Prob": [float(p) for p in topk.values.tolist()],
            }
            st.bar_chart(top_df, x="Digit", y="Prob")
        st.markdown("</div>", unsafe_allow_html=True)
        
st.caption("Model auto-selects CUDA if available.")

