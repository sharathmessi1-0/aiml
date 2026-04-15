from flask import Flask, request, jsonify, render_template
import tensorflow as tf
import numpy as np
from PIL import Image
import io

app = Flask(__name__)

# Load your trained model
model = tf.keras.models.load_model('model/plant_disease_model.h5')

# Your class labels (match your training order)
CLASS_NAMES = [
    'Apple___Apple_scab', 'Apple___Black_rot', 'Apple___Cedar_apple_rust',
    'Apple___healthy', 'Tomato___Early_blight', 'Tomato___Late_blight',
    'Tomato___healthy',
    # ... add all your classes
]

# Treatment suggestions per disease
TREATMENTS = {
    'Apple___Apple_scab': 'Apply fungicide sprays. Remove infected leaves.',
    'Apple___Black_rot': 'Prune infected branches. Use copper-based fungicide.',
    'Tomato___Early_blight': 'Use chlorothalonil fungicide. Rotate crops.',
    'Tomato___Late_blight': 'Apply mancozeb fungicide. Destroy infected plants.',
    'Apple___healthy': 'Plant is healthy! Maintain regular watering.',
    'Tomato___healthy': 'Plant is healthy! No treatment needed.',
    # ... add for all classes
}

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400

    file = request.files['file']
    img = Image.open(io.BytesIO(file.read())).resize((224, 224))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    predictions = model.predict(img_array)
    confidence = float(np.max(predictions)) * 100
    predicted_class = CLASS_NAMES[np.argmax(predictions)]
    treatment = TREATMENTS.get(predicted_class, 'Consult a plant expert.')

    return jsonify({
        'disease': predicted_class.replace('___', ' → '),
        'confidence': round(confidence, 2),
        'treatment': treatment
    })

if __name__ == '__main__':
    app.run(debug=True)
