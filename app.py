#!/usr/bin/env python3
"""
Flask Web Application for Resume Classification
Deploys the RNN model as a REST API with a web interface.
"""

import os
import pickle
import torch
import numpy as np
from flask import Flask, render_template, request, jsonify
from src.data_preprocessing import ResumePreprocessor
from src.model import ResumeClassifierRNN, CNNTextClassifier

app = Flask(__name__)

# Configuration
MODEL_PATH = os.path.join('models', 'resume_model.pth')
PREPROCESSOR_PATH = os.path.join('models', 'preprocessor.pkl')
CONFIG_PATH = os.path.join('models', 'model_config.pkl')
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


class ResumeClassifierAPI:
    """API for resume classification."""
    
    def __init__(self):
        self.device = DEVICE
        self.preprocessor = self._load_preprocessor()
        self.model = self._load_model()
    
    def _load_preprocessor(self):
        """Load the preprocessor."""
        with open(PREPROCESSOR_PATH, 'rb') as f:
            return pickle.load(f)
    
    def _load_model(self):
        """Load the trained model."""
        # Load config
        with open(CONFIG_PATH, 'rb') as f:
            config = pickle.load(f)
        
        model_type = config.get('type', 'rnn')
        
        if model_type == 'rnn':
            model = ResumeClassifierRNN(
                vocab_size=self.preprocessor.vocab_size,
                num_classes=self.preprocessor.num_classes,
                **config.get('kwargs', {})
            )
        else:
            model = CNNTextClassifier(
                vocab_size=self.preprocessor.vocab_size,
                num_classes=self.preprocessor.num_classes,
                **config.get('kwargs', {})
            )
        
        # Load checkpoint
        checkpoint = torch.load(MODEL_PATH, map_location=self.device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(self.device)
        model.eval()
        
        return model
    
    def predict(self, resume_text):
        """Predict category for a resume."""
        # Preprocess
        indices = self.preprocessor.text_to_indices(resume_text)
        padded_indices = self.preprocessor.pad_sequence(indices)
        
        # Convert to tensor
        input_tensor = torch.tensor([padded_indices], dtype=torch.long).to(self.device)
        
        # Predict
        with torch.no_grad():
            logits = self.model(input_tensor)
            probs = torch.softmax(logits, dim=1)
            confidence, prediction = torch.max(probs, dim=1)
        
        # Get category name
        category = self.preprocessor.label_encoder.inverse_transform([prediction.item()])[0]
        
        return category, confidence.item()
    
    def get_top_k_predictions(self, resume_text, k=5):
        """Get top-k predictions."""
        # Preprocess
        indices = self.preprocessor.text_to_indices(resume_text)
        padded_indices = self.preprocessor.pad_sequence(indices)
        
        # Convert to tensor
        input_tensor = torch.tensor([padded_indices], dtype=torch.long).to(self.device)
        
        # Predict
        with torch.no_grad():
            logits = self.model(input_tensor)
            probs = torch.softmax(logits, dim=1)
        
        # Get top-k
        top_probs, top_indices = torch.topk(probs[0], k)
        
        results = []
        for prob, idx in zip(top_probs.tolist(), top_indices.tolist()):
            category = self.preprocessor.label_encoder.inverse_transform([idx])[0]
            results.append({
                'category': category,
                'probability': round(prob * 100, 2)
            })
        
        return results


# Initialize classifier
classifier = None


def get_classifier():
    """Get or initialize the classifier."""
    global classifier
    if classifier is None:
        try:
            classifier = ResumeClassifierAPI()
        except FileNotFoundError:
            return None
    return classifier


@app.route('/')
def home():
    """Render the home page."""
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    """API endpoint for single prediction."""
    data = request.get_json()
    
    if not data or 'resume' not in data:
        return jsonify({'error': 'No resume text provided'}), 400
    
    resume_text = data['resume']
    
    clf = get_classifier()
    if clf is None:
        return jsonify({'error': 'Model not found. Please train the model first.'}), 400
    
    try:
        category, confidence = clf.predict(resume_text)
        top_k = clf.get_top_k_predictions(resume_text, k=5)
        
        return jsonify({
            'predicted_category': category,
            'confidence': round(confidence * 100, 2),
            'top_predictions': top_k
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/batch_predict', methods=['POST'])
def batch_predict():
    """API endpoint for batch prediction."""
    data = request.get_json()
    
    if not data or 'resumes' not in data:
        return jsonify({'error': 'No resumes provided'}), 400
    
    resumes = data['resumes']
    
    clf = get_classifier()
    if clf is None:
        return jsonify({'error': 'Model not found. Please train the model first.'}), 400
    
    results = []
    for resume in resumes:
        category, confidence = clf.predict(resume)
        results.append({
            'resume_preview': resume[:100] + '...' if len(resume) > 100 else resume,
            'predicted_category': category,
            'confidence': round(confidence * 100, 2)
        })
    
    return jsonify({'predictions': results})


@app.route('/categories', methods=['GET'])
def get_categories():
    """Get list of categories."""
    clf = get_classifier()
    if clf is None:
        return jsonify({'error': 'Model not found'}), 400
    
    categories = clf.preprocessor.label_encoder.classes_.tolist()
    return jsonify({'categories': categories})


@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint."""
    clf = get_classifier()
    if clf is None:
        return jsonify({'status': 'error', 'message': 'Model not loaded'}), 500
    return jsonify({'status': 'ok', 'device': DEVICE})


if __name__ == '__main__':
    print("=" * 60)
    print("Resume Classification API")
    print("=" * 60)
    print(f"Device: {DEVICE}")
    print(f"Model path: {MODEL_PATH}")
    print(f"Preprocessor path: {PREPROCESSOR_PATH}")
    print("\nStarting server...")
    print("Open http://localhost:5000 in your browser")
    print("=" * 60)
    
    app.run(host='0.0.0.0', port=5000, debug=True)
