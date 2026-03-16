from flask import Flask, render_template, request, jsonify
import os
import numpy as np
import tensorflow as tf
from src.utils.preprocess import audio_to_melspectrogram

app = Flask(__name__)

# Configuration
UPLOAD_FOLDER = 'uploads'
MODEL_PATH = 'src/models/mosquito_classifier.h5'
ALLOWED_EXTENSIONS = {'wav'}

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load Model
print("Loading model...")
model = tf.keras.models.load_model(MODEL_PATH)
SPECIES_MAP = {0: "Aedes aegypti", 1: "Anopheles gambiae", 2: "Culex quinquefasciatus"}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
        
    if file and allowed_file(file.filename):
        filepath = os.path.join(UPLOAD_FOLDER, file.filename)
        file.save(filepath)
        
        # Preprocess
        try:
            # Note: audio_to_melspectrogram expects a file path
            spectrogram = audio_to_melspectrogram(filepath)
            
            if spectrogram is None:
                return jsonify({'error': 'Error processing audio file'}), 500
                
            # Prepare for model (add batch and channel dims if needed, though preprocess returns (128,128))
            # Preprocess returns (128, 128), we need (1, 128, 128, 1)
            spectrogram = np.expand_dims(spectrogram, axis=-1)
            spectrogram = np.expand_dims(spectrogram, axis=0)
            
            # Predict
            pred = model.predict(spectrogram)
            class_idx = np.argmax(pred)
            confidence = float(np.max(pred))
            species_name = SPECIES_MAP.get(class_idx, "Unknown")
            
            # Clean up
            os.remove(filepath)
            
            return jsonify({
                'species': species_name,
                'confidence': f"{confidence:.2%}",
                'raw_scores': pred.tolist()
            })
            
        except Exception as e:
            return jsonify({'error': str(e)}), 500
            
    return jsonify({'error': 'Invalid file type'}), 400

if __name__ == '__main__':
    app.run(debug=True, port=5000)
