"""EcoSort - Streamlit demo (educational prototype).

Run:  streamlit run app.py
Needs the trained model file at model/mobilenetv2_finetuned.keras
(created by EcoSort_Colab_final.ipynb).
"""
import numpy as np
import streamlit as st
from PIL import Image, ImageOps
from tensorflow import keras

CLASS_NAMES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
MODEL_PATH = "model/mobilenetv2_finetuned.keras"
IMG_SIZE = 224


@st.cache_resource(show_spinner="Loading model...")
def load_model():
    # The saved model already contains the rescaling layer, so no extra preprocessing is needed.
    return keras.models.load_model(MODEL_PATH)


def preprocess(img: Image.Image) -> np.ndarray:
    # Same preprocessing as in training: fix phone rotation, RGB, 224x224 bilinear.
    img = ImageOps.exif_transpose(img).convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    return np.asarray(img, dtype="float32")


st.set_page_config(page_title="EcoSort", page_icon="♻️", layout="centered")
st.title("♻️ EcoSort: waste category assistant")
st.caption(
    "Educational prototype. It predicts a material category from a photo. "
    "It does NOT know local recycling rules and is not a guaranteed recycling decision."
)

threshold = st.sidebar.slider("Ask for a manual check below this confidence", 0.0, 1.0, 0.60, 0.05)
st.sidebar.markdown("Classes: " + ", ".join(CLASS_NAMES))

source = st.radio("Image source", ["Upload a photo", "Use camera"], horizontal=True)
file = st.file_uploader("Choose a JPG or PNG", type=["jpg", "jpeg", "png"]) if source == "Upload a photo" else st.camera_input("Take a photo")

if file is not None:
    img = Image.open(file)
    model = load_model()
    probs = model.predict(preprocess(img)[None], verbose=0)[0]
    order = np.argsort(-probs)[:3]

    col1, col2 = st.columns(2)
    with col1:
        st.image(img, caption="Your photo", use_container_width=True)
    with col2:
        st.metric("Prediction", CLASS_NAMES[order[0]].capitalize(), f"{probs[order[0]]:.0%} confident")
        st.bar_chart({CLASS_NAMES[i]: float(probs[i]) for i in order})

    if probs[order[0]] < threshold:
        st.warning("Low confidence: please check this item manually.")
    st.info("Remember: a high confidence is a hint, not a guarantee. Some wrong predictions were 98-100% confident.")
else:
    st.write("Upload or capture a photo of a single waste item to see a prediction.")
