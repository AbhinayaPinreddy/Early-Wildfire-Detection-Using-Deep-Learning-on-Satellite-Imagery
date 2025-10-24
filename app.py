import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np

# -----------------------------
# 1. Load trained model
# -----------------------------
model = tf.keras.models.load_model(r"C:\Users\abhin\OneDrive\Desktop\wildfire_project\fire_nofire_model.h5")

# Class names
class_names = ["fire", "nofire"]

# -----------------------------
# 2. Streamlit App UI
# -----------------------------
st.title("🔥 Fire Detection App")
st.write("Upload an image and the model will tell if it contains fire or not.")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg","jpeg","png"])

if uploaded_file is not None:
    # Load image
    image = Image.open(uploaded_file).convert("RGB")
    
    # Display uploaded image
    st.image(image, caption='Uploaded Image', use_column_width=True)
    
    # Preprocess image
    img_array = np.array(image.resize((128,128))) / 255.0
    img_array = np.expand_dims(img_array, axis=0)  # batch dimension
    
    # Make prediction
    prediction_probs = model.predict(img_array)
    predicted_class = np.argmax(prediction_probs, axis=1)[0]  # get class index
    confidence = prediction_probs[0][predicted_class]

    st.write(f"Prediction: **{class_names[predicted_class].upper()}**")
    st.write(f"Confidence: {confidence*100:.2f}%")
