import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image

# Load model
model = tf.keras.models.load_model(
    'model/plant_disease_model.h5'
)

# Disease labels
class_names = [
    'Potato___Early_blight',
    'Potato___Late_blight',
    'Potato___healthy',
]

# Load image
img_path = 'test.jpg'

img = image.load_img(img_path,
                     target_size=(128,128))

img_array = image.img_to_array(img)
img_array = np.expand_dims(img_array, axis=0)
img_array = img_array / 255.0

# Prediction
prediction = model.predict(img_array)

predicted_class = class_names[np.argmax(prediction)]

print("Prediction:", predicted_class)