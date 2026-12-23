"""Step 5: Streamlit web app.   Run with:  streamlit run app.py"""
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image, UnidentifiedImageError
from tensorflow import keras

from preprocessing import CLASS_NAMES, preprocess_image

MODEL_PATH = Path(__file__).resolve().parent / "model" / "waste_classifier.keras"
THRESHOLD = 0.60
TIPS = {"cardboard": "Flatten it and keep it dry before recycling.",
        "glass": "Rinse it and handle broken pieces carefully.",
        "metal": "Empty and rinse cans before recycling.",
        "paper": "Keep it clean; greasy paper usually cannot be recycled.",
        "plastic": "Empty and rinse it, and check your local recycling rules."}

st.set_page_config(page_title="Smart Waste Classifier", page_icon="♻️", layout="centered")


@st.cache_resource          # load the model only once
def load_model():
    return keras.models.load_model(MODEL_PATH)


st.title("♻️ Smart Waste Classification")
st.write("Upload a photo of **one** waste item. A CNN trained on TrashNet predicts whether "
         "it is cardboard, glass, metal, paper or plastic.")
st.caption("Works best with a single object on a plain, light background.")

if not MODEL_PATH.exists():
    st.error("Model file not found. Train it first:  python train.py")
    st.stop()

# Changing the widget key gives an empty uploader (used by the reset button)
st.session_state.setdefault("uploader_key", 0)
uploaded = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png", "webp", "bmp"],
                            key=f"upload_{st.session_state.uploader_key}")

if uploaded:
    try:
        image = Image.open(uploaded)
        image.load()
        pixels = preprocess_image(image)          # same function as training
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        st.error("This file could not be read as an image. Please upload another one.")
    else:
        probabilities = load_model().predict(pixels[None, ...], verbose=0)[0]
        best = int(probabilities.argmax())
        name, confidence = CLASS_NAMES[best], float(probabilities[best])

        left, right = st.columns(2)
        left.image(image, caption="Uploaded image", width="stretch")
        with right:
            if confidence >= THRESHOLD:
                st.success(f"Prediction: **{name.title()}**")
                st.metric("Confidence", f"{confidence:.1%}")
                st.info(TIPS[name])
            else:
                st.warning("**Uncertain prediction.** Try a clearer photo of a single item. "
                           "It may also be something outside the five categories.")
                st.metric(f"Best guess: {name.title()}", f"{confidence:.1%}")

        st.subheader("Probability of each category")
        for label, p in zip(CLASS_NAMES, probabilities):
            st.progress(float(p), text=f"{label.title()}: {p:.1%}")

    if st.button("Upload another image"):
        st.session_state.uploader_key += 1
        st.rerun()

st.divider()
st.caption("Student project. The model can be wrong, even when confidence is high, and it "
           "cannot reliably recognise objects outside its five classes.")
