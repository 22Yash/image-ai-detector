from flask import Flask, request, jsonify, render_template, send_from_directory
from flask_cors import CORS
import os
import cv2
import numpy as np
from werkzeug.utils import secure_filename
import tensorflow as tf
from config import *
from utils.data_loader import DataLoader
from utils.gradcam import GradCAM
import base64

app = Flask(__name__)
CORS(app, resources={r"/*": {"origins": "http://localhost:3000"}})

# Configuration
app.config['UPLOAD_FOLDER'] = UPLOAD_DIR
app.config['MAX_CONTENT_LENGTH'] = MAX_FILE_SIZE

# Global variables
model = None
data_loader = None
gradcam = None

def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def load_model_and_tools():
    """Load model and initialize tools"""
    global model, data_loader, gradcam
    
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model not found at {MODEL_PATH}. Train the model first!")
    
    print("📥 Loading model...")
    model = tf.keras.models.load_model(MODEL_PATH)
    
    print("🔧 Initializing tools...")
    data_loader = DataLoader()
    gradcam = GradCAM(model)
    
    print("✅ Model and tools loaded!")

@app.route('/')
def index():
    """Serve main page"""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Handle image upload and prediction"""
    try:
        # Check if file is present
        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400
        
        file = request.files['file']
        
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if not allowed_file(file.filename):
            return jsonify({'error': 'Invalid file type. Use PNG, JPG, or JPEG'}), 400
        
        # Save file
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # Preprocess image
        img_array = data_loader.preprocess_single_image(filepath)
        
        if img_array is None:
            return jsonify({'error': 'Failed to process image'}), 500
        
        # Make prediction
        prediction = model.predict(img_array, verbose=0)[0][0]
        
        # CIFAKE dataset: FAKE=0, REAL=1 (alphabetical order)
        # prediction close to 0 = FAKE, close to 1 = REAL
        is_real = prediction > 0.5
        
        if is_real:
            label = "Real"
            confidence = float(prediction)  # Confidence it's real
        else:
            label = "AI-Generated"
            confidence = float(1 - prediction)  # Confidence it's fake
        
        response = {
            'prediction': label,
            'confidence': confidence,
            'filename': filename
        }
        
        # Generate heatmap only if AI-generated
        if not is_real:
            try:
                overlaid_img, heatmap = gradcam.generate_and_overlay(filepath, img_array)
                
                # Save heatmap
                heatmap_filename = f"heatmap_{filename}"
                heatmap_path = os.path.join(app.config['UPLOAD_FOLDER'], heatmap_filename)
                cv2.imwrite(heatmap_path, cv2.cvtColor(overlaid_img, cv2.COLOR_RGB2BGR))
                
                response['heatmap'] = heatmap_filename
            except Exception as e:
                print(f"Heatmap generation failed: {e}")
                response['heatmap'] = None
        else:
            response['heatmap'] = None
        
        return jsonify(response)
    
    except Exception as e:
        print(f"Error in prediction: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/uploads/<filename>')
def uploaded_file(filename):
    """Serve uploaded files"""
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

@app.route('/health')
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None
    })

if __name__ == '__main__':
    # Create directories
    create_directories()
    
    # Load model
    try:
        load_model_and_tools()
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        print("⚠️ Train the model first by running: python train_model.py")
        exit(1)
    
    # Run app
    print("\n" + "="*60)
    print("🚀 AI IMAGE DETECTOR - WEB APP")
    print("="*60)
    print("🌐 Open: http://localhost:5000")
    print("="*60 + "\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)