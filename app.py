import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# Load model
model = tf.keras.models.load_model("model/plant_disease_model.h5")

# Class names (must match your training)
class_names = [
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy"
]
st.write("Number of class names:", len(class_names))

st.title("🌿 Plant Disease Detection System")

st.write("Upload a leaf image and check disease")

# Upload image
uploaded_file = st.file_uploader("Choose an image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", width=400)

    # Preprocess image
    img = image.resize((128, 128))
    img_array = np.array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0

    # Prediction
   # Prediction
prediction = model.predict(img_array)

predicted_index = np.argmax(prediction)

st.write("Predicted index:", predicted_index)
st.write("Number of class names:", len(class_names))

if predicted_index < len(class_names):
    predicted_class = class_names[predicted_index]
    st.success(f"Prediction: {predicted_class}")
else:
    st.error(f"Model predicted class {predicted_index}, but class_names contains only {len(class_names)} classes.")