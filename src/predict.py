"""
Prediction Module for Resume Classification
Handles loading trained models and making predictions on new resumes.
"""

import os
import torch
import torch.nn as nn
import numpy as np
from typing import List, Dict, Tuple
import pickle

from .data_preprocessing import ResumePreprocessor
from .model import ResumeClassifierRNN, CNNTextClassifier


class ResumePredictor:
    """Predictor class for resume classification."""
    
    def __init__(self, model_path: str, preprocessor_path: str,
                 device: str = 'cuda' if torch.cuda.is_available() else 'cpu'):
        """
        Initialize the predictor.
        
        Args:
            model_path: Path to saved model checkpoint
            preprocessor_path: Path to saved preprocessor
            device: Device to run inference on
        """
        self.device = device
        self.preprocessor = self._load_preprocessor(preprocessor_path)
        self.model = self._load_model(model_path)
        self.model.eval()
    
    def _load_preprocessor(self, path: str) -> ResumePreprocessor:
        """Load saved preprocessor."""
        with open(path, 'rb') as f:
            return pickle.load(f)
    
    def _load_model(self, path: str) -> nn.Module:
        """Load saved model."""
        checkpoint = torch.load(path, map_location=self.device)
        
        # Load model config from separate file
        config_path = os.path.join(os.path.dirname(path), 'model_config.pkl')
        with open(config_path, 'rb') as f:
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
        
        model.load_state_dict(checkpoint['model_state_dict'])
        return model.to(self.device)
    
    def predict_single(self, resume_text: str) -> Tuple[str, float]:
        """
        Predict category for a single resume.
        
        Args:
            resume_text: Raw resume text
            
        Returns:
            Tuple of (predicted_category, confidence)
        """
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
    
    def predict_batch(self, resume_texts: List[str]) -> List[Dict]:
        """
        Predict categories for multiple resumes.
        
        Args:
            resume_texts: List of resume texts
            
        Returns:
            List of dictionaries with predictions
        """
        results = []
        
        for text in resume_texts:
            category, confidence = self.predict_single(text)
            results.append({
                'resume_text': text[:100] + '...' if len(text) > 100 else text,
                'predicted_category': category,
                'confidence': confidence
            })
        
        return results
    
    def get_top_k_predictions(self, resume_text: str, k: int = 5) -> List[Dict]:
        """
        Get top-k predictions for a resume.
        
        Args:
            resume_text: Raw resume text
            k: Number of top predictions to return
            
        Returns:
            List of dictionaries with top-k predictions
        """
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
                'probability': prob
            })
        
        return results


class ResumePredictorFast:
    """
    Lightweight predictor for inference without loading full model.
    Uses precomputed embeddings and simple classifier.
    """
    
    def __init__(self, preprocessor: ResumePreprocessor, model_weights: Dict):
        """
        Initialize the fast predictor.
        
        Args:
            preprocessor: Fitted preprocessor
            model_weights: Dictionary of model weights
        """
        self.preprocessor = preprocessor
        self.weights = model_weights
    
    def predict_single(self, resume_text: str) -> Tuple[str, float]:
        """Fast single prediction using cached weights."""
        indices = self.preprocessor.text_to_indices(resume_text)
        padded_indices = self.preprocessor.pad_sequence(indices)
        
        # Simple bag-of-words + linear classifier
        bow = np.zeros(self.preprocessor.vocab_size)
        for idx in padded_indices:
            bow[idx] += 1
        
        # Apply learned weights (simplified)
        scores = bow @ self.weights['W'] + self.weights['b']
        pred_idx = np.argmax(scores)
        confidence = np.exp(scores[pred_idx]) / np.sum(np.exp(scores))
        
        category = self.preprocessor.label_encoder.inverse_transform([pred_idx])[0]
        return category, confidence


if __name__ == "__main__":
    print("Testing ResumePredictor...")
    
    # Create sample resume
    sample_resume = """
    John Doe
    Software Engineer
    
    Skills: Python, Machine Learning, Deep Learning, TensorFlow, PyTorch
    Experience: 5 years in software development
    Education: Master's in Computer Science
    
    Worked on:
    - Machine Learning models for classification
    - Deep Learning neural networks
    - Natural Language Processing
    - Web development with Django and Flask
    """
    
    # Test preprocessing
    preprocessor = ResumePreprocessor()
    preprocessor.vocab_size = 10000
    preprocessor.num_classes = 24
    preprocessor.word_to_idx = {'<PAD>': 0, '<UNK>': 1}
    preprocessor.idx_to_word = {0: '<PAD>', 1: '<UNK>'}
    
    indices = preprocessor.text_to_indices(sample_resume)
    print(f"Text indices (first 10): {indices[:10]}")
    print(f"Number of tokens: {len(indices)}")
