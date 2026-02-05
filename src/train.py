"""
Training Module for Resume Classification Model
Handles model training, validation, and evaluation.
"""

import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
from typing import Dict, Tuple, Optional
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score

from .model import ResumeClassifierRNN, CNNTextClassifier


class Trainer:
    """Trainer class for resume classification model."""
    
    def __init__(self, model: nn.Module, train_loader: DataLoader,
                 val_loader: DataLoader, test_loader: DataLoader,
                 device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
                 learning_rate: float = 0.001):
        """
        Initialize the trainer.
        
        Args:
            model: PyTorch model
            train_loader: Training data loader
            val_loader: Validation data loader
            test_loader: Test data loader
            device: Device to train on ('cuda' or 'cpu')
            learning_rate: Learning rate for optimizer
        """
        self.model = model.to(device)
        self.device = device
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        
        # Loss function
        self.criterion = nn.CrossEntropyLoss()
        
        # Optimizer
        self.optimizer = optim.Adam(model.parameters(), lr=learning_rate)
        
        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=2
        )
        
        # Training history
        self.history = {
            'train_loss': [], 'train_acc': [], 'train_f1': [],
            'val_loss': [], 'val_acc': [], 'val_f1': []
        }
        
        # Best model tracking
        self.best_val_acc = -1.0
        self.best_model_state = None
    
    def train_epoch(self) -> Tuple[float, float, float]:
        """
        Train for one epoch.
        
        Returns:
            Tuple of (loss, accuracy, f1_score)
        """
        self.model.train()
        total_loss = 0
        all_preds = []
        all_labels = []
        
        pbar = tqdm(self.train_loader, desc='Training')
        for batch_x, batch_y in pbar:
            batch_x = batch_x.to(self.device)
            batch_y = batch_y.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(batch_x)
            loss = self.criterion(outputs, batch_y)
            
            # Backward pass
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            
            # Statistics
            total_loss += loss.item()
            preds = torch.argmax(outputs, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(batch_y.cpu().numpy())
            
            pbar.set_postfix({'loss': loss.item()})
        
        avg_loss = total_loss / len(self.train_loader)
        accuracy = accuracy_score(all_labels, all_preds)
        f1 = f1_score(all_labels, all_preds, average='weighted')
        
        return avg_loss, accuracy, f1
    
    def validate(self) -> Tuple[float, float, float]:
        """
        Validate the model.
        
        Returns:
            Tuple of (loss, accuracy, f1_score)
        """
        self.model.eval()
        total_loss = 0
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for batch_x, batch_y in tqdm(self.val_loader, desc='Validating'):
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)
                
                outputs = self.model(batch_x)
                loss = self.criterion(outputs, batch_y)
                
                total_loss += loss.item()
                preds = torch.argmax(outputs, dim=1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(batch_y.cpu().numpy())
        
        avg_loss = total_loss / len(self.val_loader)
        accuracy = accuracy_score(all_labels, all_preds)
        f1 = f1_score(all_labels, all_preds, average='weighted')
        
        return avg_loss, accuracy, f1
    
    def train(self, num_epochs: int, save_path: str = None,
              early_stopping_patience: int = 5) -> Dict:
        """
        Train the model for multiple epochs.
        
        Args:
            num_epochs: Number of training epochs
            save_path: Path to save best model
            early_stopping_patience: Patience for early stopping
            
        Returns:
            Training history dictionary
        """
        print(f"Starting training on {self.device}")
        print(f"Number of epochs: {num_epochs}")
        print("-" * 50)
        
        epochs_without_improvement = 0
        
        for epoch in range(num_epochs):
            epoch_start = time.time()
            print(f"\nEpoch {epoch + 1}/{num_epochs}")
            
            # Training
            train_loss, train_acc, train_f1 = self.train_epoch()
            
            # Validation
            val_loss, val_acc, val_f1 = self.validate()
            
            # Update scheduler
            self.scheduler.step(val_loss)
            
            # Record history
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['train_f1'].append(train_f1)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            self.history['val_f1'].append(val_f1)
            
            epoch_time = time.time() - epoch_start
            print(f"\nEpoch {epoch + 1} completed in {epoch_time:.2f}s")
            print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | Train F1: {train_f1:.4f}")
            print(f"Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.4f} | Val F1:   {val_f1:.4f}")
            
            # Save best model
            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                self.best_model_state = self.model.state_dict().copy()
                epochs_without_improvement = 0
                
                if save_path:
                    self.save_model(save_path)
                    print(f"New best model saved with Val Acc: {val_acc:.4f}")
            else:
                epochs_without_improvement += 1
            
            # Early stopping
            if epochs_without_improvement >= early_stopping_patience:
                print(f"\nEarly stopping triggered after {epoch + 1} epochs")
                break
        
        print("\nTraining completed!")
        print(f"Best Validation Accuracy: {self.best_val_acc:.4f}")
        
        # Save final model if no improvement was made but we want to keep it
        if save_path and self.best_model_state is not None:
            self.save_model(save_path)
            print(f"Model saved to: {save_path}")
        
        return self.history
    
    def save_model(self, path: str):
        """Save the model checkpoint."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({
            'model_state_dict': self.best_model_state,
            'best_val_acc': self.best_val_acc,
            'history': self.history
        }, path)
    
    def load_model(self, path: str):
        """Load a saved model."""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.best_val_acc = checkpoint['best_val_acc']
        self.history = checkpoint['history']
    
    def evaluate(self, test_loader: DataLoader = None) -> Dict:
        """
        Evaluate the model on test set.
        
        Args:
            test_loader: Test data loader (uses default if None)
            
        Returns:
            Dictionary containing evaluation metrics
        """
        if test_loader is None:
            test_loader = self.test_loader
        
        self.model.eval()
        all_preds = []
        all_labels = []
        all_probs = []
        
        with torch.no_grad():
            for batch_x, batch_y in tqdm(test_loader, desc='Evaluating'):
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)
                
                outputs = self.model(batch_x)
                probs = torch.softmax(outputs, dim=1)
                preds = torch.argmax(outputs, dim=1)
                
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(batch_y.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())
        
        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        all_probs = np.array(all_probs)
        
        # Calculate metrics
        accuracy = accuracy_score(all_labels, all_preds)
        f1 = f1_score(all_labels, all_preds, average='weighted')
        
        # Classification report
        report = classification_report(all_labels, all_preds, output_dict=True)
        
        # Confusion matrix
        cm = confusion_matrix(all_labels, all_preds)
        
        return {
            'accuracy': accuracy,
            'f1_score': f1,
            'classification_report': report,
            'confusion_matrix': cm,
            'predictions': all_preds,
            'probabilities': all_probs
        }
    
    def print_evaluation_results(self, eval_results: Dict):
        """Print formatted evaluation results."""
        print("\n" + "=" * 50)
        print("EVALUATION RESULTS")
        print("=" * 50)
        print(f"Accuracy: {eval_results['accuracy']:.4f}")
        print(f"F1 Score (weighted): {eval_results['f1_score']:.4f}")
        print("\nClassification Report:")
        print("-" * 50)
        print(classification_report(
            eval_results['predictions'],
            eval_results['labels'] if 'labels' in eval_results else eval_results['predictions'],
            target_names=['Class ' + str(i) for i in range(len(eval_results['classification_report']) - 3)]
        ))


def create_model(model_type: str = 'rnn', vocab_size: int = 10000,
                 num_classes: int = 24, **kwargs) -> nn.Module:
    """
    Create a model based on type.
    
    Args:
        model_type: Type of model ('rnn' or 'cnn')
        vocab_size: Vocabulary size
        num_classes: Number of output classes
        **kwargs: Additional model arguments
        
    Returns:
        PyTorch model instance
    """
    if model_type.lower() == 'rnn':
        return ResumeClassifierRNN(
            vocab_size=vocab_size,
            num_classes=num_classes,
            **kwargs
        )
    elif model_type.lower() == 'cnn':
        return CNNTextClassifier(
            vocab_size=vocab_size,
            num_classes=num_classes,
            **kwargs
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}")


if __name__ == "__main__":
    print("Testing Trainer class...")
    
    # Create dummy data
    from .data_preprocessing import ResumeDataset
    
    vocab_size = 10000
    num_classes = 24
    batch_size = 32
    
    # Create model
    model = create_model(
        model_type='rnn',
        vocab_size=vocab_size,
        num_classes=num_classes,
        embedding_dim=128,
        hidden_dim=256,
        num_layers=2,
        use_attention=True
    )
    
    # Dummy datasets
    X_train = np.random.randint(0, vocab_size, (100, 500))
    y_train = np.random.randint(0, num_classes, (100,))
    
    train_dataset = ResumeDataset(X_train, y_train)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    
    print(f"Model created: {model.__class__.__name__}")
    print(f"Number of parameters: {sum(p.numel() for p in model.parameters()):,}")
