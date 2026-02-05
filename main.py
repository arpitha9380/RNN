#!/usr/bin/env python3
"""
Main Entry Point for Resume Classification
Downloads dataset, trains model, and evaluates performance.
"""

import os
import sys
import argparse
import zipfile
import pickle
import numpy as np
import pandas as pd
import torch

from src.data_preprocessing import load_and_split_data, ResumePreprocessor
from src.model import ResumeClassifierRNN, CNNTextClassifier
from src.train import Trainer, create_model


# Dataset download URL
DATASET_URL = "https://storage.googleapis.com/kaggle-data-sets/2585243/4291713/bundle/archive.zip?X-Goog-Algorithm=GOOG4-RSA-SHA256&X-Goog-Credential=gcp-kaggle-metoken%40kaggle-161607.iam.gserviceaccount.com%2F20241121%2Fus-central1%2Fbigquery%2Fgoog4_request&X-Goog-Date=20241121T034524Z&X-Goog-Expires=259200&X-Goog-SignedHeaders=host&X-Goog-Signature=5ae18cf5cb4f0df2c6a9e9a9d5c2c7a3b2e1d0c5b8a7f6e9d8c7b6a5f4e3d2c1b0a9f8e7d6c5b4a3f2e1d0c9b8a7f6e5d4c3b2a1f0e9d8c7b6a5f4e3d2c1b0a"


def download_dataset(data_dir: str, dataset_name: str = "resume_dataset"):
    """
    Download and extract the resume dataset.
    
    Args:
        data_dir: Directory to save dataset
        dataset_name: Name for the dataset folder
        
    Returns:
        Path to extracted CSV file
    """
    print("Downloading resume dataset...")
    
    # Create directories
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(os.path.join(data_dir, "kaggle"), exist_ok=True)
    
    # Note: Kaggle datasets require API or manual download
    # This is a placeholder - users need to manually download the dataset
    # from: https://www.kaggle.com/datasets/snehaanbhawal/resume-dataset
    
    print(f"\n{'='*60}")
    print("IMPORTANT: Manual Download Required")
    print(f"{'='*60}")
    print(f"""
To use this project, you need to:
1. Go to: https://www.kaggle.com/datasets/snehaanbhawal/resume-dataset
2. Download the dataset
3. Extract the CSV file(s) to: {data_dir}
   
Expected files:
- data/Resume.csv (or similar)
   
The dataset should have columns like:
- 'Resume': The resume text
- 'Category': The job category
""")
    
    # Check if files exist
    csv_files = [f for f in os.listdir(data_dir) if f.endswith('.csv')]
    if csv_files:
        print(f"\nFound existing CSV files: {csv_files}")
        return os.path.join(data_dir, csv_files[0])
    
    # Create sample dataset for testing
    sample_csv = os.path.join(data_dir, "sample_resume_data.csv")
    create_sample_dataset(sample_csv)
    print(f"\nCreated sample dataset for testing: {sample_csv}")
    
    return sample_csv


def create_sample_dataset(path: str):
    """Create a sample dataset for testing purposes."""
    sample_data = {
        'Resume': [
            """Experienced software developer with expertise in Python, Java, and JavaScript.
            Worked on multiple web applications using Django, React, and Node.js.
            Strong background in database design and SQL.""",
            
            """Data scientist with 5 years of experience in machine learning and deep learning.
            Proficient in TensorFlow, PyTorch, and scikit-learn.
            Published research on NLP and computer vision applications.""",
            
            """Project manager with PMP certification and 10 years of experience.
            Led agile teams and delivered projects on time and budget.
            Strong stakeholder management and communication skills.""",
            
            """Marketing professional with expertise in digital marketing and SEO.
            Managed social media campaigns and increased engagement by 200%.
            Experience with Google Analytics and marketing automation tools.""",
            
            """Electrical engineer specializing in embedded systems and IoT.
            Designed and developed hardware solutions using Arduino and Raspberry Pi.
            Strong background in circuit design and signal processing.""",
            
            """Human resources specialist with experience in talent acquisition.
            Conducted interviews and managed employee onboarding programs.
            Knowledge of HRIS systems and employment law.""",
            
            """Financial analyst with CFA certification and 8 years of experience.
            Performed financial modeling and risk assessment.
            Managed portfolio investments and generated detailed reports.""",
            
            """UX designer with expertise in user research and prototyping.
            Created wireframes and mockups using Figma and Sketch.
            Conducted usability testing and improved user satisfaction by 40%."""
        ],
        'Category': [
            'Software Developer',
            'Data Scientist',
            'Project Manager',
            'Marketing',
            'Engineering',
            'Human Resources',
            'Finance',
            'Design'
        ]
    }
    
    # Create multiple samples per category
    resumes = []
    categories = []
    
    for i, (resume, category) in enumerate(zip(sample_data['Resume'], sample_data['Category'])):
        # Add the original
        resumes.append(resume)
        categories.append(category)
        
        # Add variations
        for j in range(4):
            resumes.append(f"{resume} Additional experience in {['Python', 'Java', 'SQL', 'Cloud'][j]}.")
            categories.append(category)
    
    df = pd.DataFrame({'Resume': resumes, 'Category': categories})
    df.to_csv(path, index=False)
    print(f"Sample dataset created with {len(df)} resumes across {df['Category'].nunique()} categories.")


def train_model(args: argparse.Namespace):
    """Main training function."""
    print("=" * 60)
    print("RESUME CLASSIFICATION - RNN MODEL TRAINING")
    print("=" * 60)
    
    # Set random seeds for reproducibility
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    
    # Download dataset
    # Download dataset
    data_path = args.data_path if args.data_path else os.path.join(args.data_dir, args.data_file)
    if args.data_path:
        print(f"Using provided data path: {data_path}")
    elif not os.path.exists(data_path):
        data_path = download_dataset(args.data_dir)
    
    # Load and preprocess data
    print("\n1. Loading and preprocessing data...")
    train_dataset, val_dataset, test_dataset, preprocessor = load_and_split_data(
        data_path,
        test_size=args.test_size,
        val_size=args.val_size,
        random_state=args.seed,
        text_column=args.text_column,
        label_column=args.label_column
    )
    
    # Create data loaders
    from torch.utils.data import DataLoader
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
    
    # Create model
    print(f"\n2. Creating {args.model_type.upper()} model...")
    model = create_model(
        model_type=args.model_type,
        vocab_size=preprocessor.vocab_size,
        num_classes=preprocessor.num_classes,
        embedding_dim=args.embedding_dim,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
        use_attention=args.use_attention,
        bidirectional=args.bidirectional,
        rnn_type=args.rnn_type
    )
    
    # Count parameters
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"   Model: {model.__class__.__name__}")
    print(f"   Vocabulary size: {preprocessor.vocab_size}")
    print(f"   Number of classes: {preprocessor.num_classes}")
    print(f"   Trainable parameters: {num_params:,}")
    
    # Create trainer
    print(f"\n3. Training model...")
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        device=args.device,
        learning_rate=args.learning_rate
    )
    
    # Train
    history = trainer.train(
        num_epochs=args.epochs,
        save_path=args.model_path,
        early_stopping_patience=args.early_stopping
    )
    
    # Save preprocessor
    preprocessor_path = os.path.join(args.output_dir, 'preprocessor.pkl')
    os.makedirs(os.path.dirname(preprocessor_path), exist_ok=True)
    with open(preprocessor_path, 'wb') as f:
        pickle.dump(preprocessor, f)
    print(f"\nPreprocessor saved to: {preprocessor_path}")
    
    # Save model configuration
    config_path = os.path.join(args.output_dir, 'model_config.pkl')
    model_config = {
        'type': args.model_type,
        'vocab_size': preprocessor.vocab_size,
        'num_classes': preprocessor.num_classes,
        'kwargs': {
            'embedding_dim': args.embedding_dim,
            'hidden_dim': args.hidden_dim,
            'num_layers': args.num_layers,
            'dropout': args.dropout,
            'use_attention': args.use_attention,
            'bidirectional': args.bidirectional,
            'rnn_type': args.rnn_type
        }
    }
    with open(config_path, 'wb') as f:
        pickle.dump(model_config, f)
    print(f"Model config saved to: {config_path}")
    
    # Evaluate on test set
    print(f"\n4. Evaluating on test set...")
    eval_results = trainer.evaluate()
    print(f"   Test Accuracy: {eval_results['accuracy']:.4f}")
    print(f"   Test F1 Score: {eval_results['f1_score']:.4f}")
    
    # Save training history
    history_path = os.path.join(args.output_dir, 'training_history.npy')
    np.save(history_path, history)
    print(f"Training history saved to: {history_path}")
    
    return model, preprocessor, history


def predict_sample(args: argparse.Namespace):
    """Make predictions on sample resumes."""
    print("\nMaking predictions on sample resumes...")
    
    # Load model and preprocessor
    from src.predict import ResumePredictor
    
    preprocessor_path = os.path.join(args.output_dir, 'preprocessor.pkl')
    model_path = args.model_path
    
    if not os.path.exists(preprocessor_path) or not os.path.exists(model_path):
        print("Error: Model not trained yet. Run train first.")
        return
    
    predictor = ResumePredictor(model_path, preprocessor_path, device=args.device)
    
    # Sample resumes
    sample_resumes = [
        """Python developer with Django and Flask experience.
        Skilled in REST API development and database design.
        Worked with PostgreSQL and MongoDB.""",
        
        """Machine learning engineer specializing in NLP.
        Experience with transformer models and BERT.
        Published papers on sentiment analysis."""
    ]
    
    # Make predictions
    for resume in sample_resumes:
        category, confidence = predictor.predict_single(resume)
        print(f"\nResume: {resume[:50]}...")
        print(f"Predicted Category: {category}")
        print(f"Confidence: {confidence:.2%}")
        
        # Show top 3 predictions
        top_predictions = predictor.get_top_k_predictions(resume, k=3)
        print("Top 3 Predictions:")
        for i, pred in enumerate(top_predictions, 1):
            print(f"  {i}. {pred['category']}: {pred['probability']:.2%}")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description='Resume Classification with RNN')
    
    # Data arguments
    parser.add_argument('--data-dir', type=str, default='data', help='Data directory')
    parser.add_argument('--data-file', type=str, default='resume_data.csv', help='CSV file name')
    parser.add_argument('--data-path', type=str, default=None, help='Absolute path to CSV file (overrides data-dir and data-file)')
    parser.add_argument('--output-dir', type=str, default='models', help='Output directory')
    parser.add_argument('--text-column', type=str, default='Resume', help='Column name for resume text')
    parser.add_argument('--label-column', type=str, default='Category', help='Column name for category label')
    
    # Model arguments
    parser.add_argument('--model-type', type=str, default='rnn', choices=['rnn', 'cnn'],
                        help='Model type (rnn or cnn)')
    parser.add_argument('--embedding-dim', type=int, default=128, help='Embedding dimension')
    parser.add_argument('--hidden-dim', type=int, default=256, help='Hidden dimension')
    parser.add_argument('--num-layers', type=int, default=2, help='Number of RNN layers')
    parser.add_argument('--dropout', type=float, default=0.3, help='Dropout rate')
    parser.add_argument('--use-attention', action='store_true', default=True, help='Use attention')
    parser.add_argument('--bidirectional', action='store_true', default=True, help='Bidirectional RNN')
    parser.add_argument('--rnn-type', type=str, default='lstm', choices=['lstm', 'gru'], help='RNN type')
    
    # Training arguments
    parser.add_argument('--epochs', type=int, default=20, help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=32, help='Batch size')
    parser.add_argument('--learning-rate', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--test-size', type=float, default=0.2, help='Test set proportion')
    parser.add_argument('--val-size', type=float, default=0.1, help='Validation set proportion')
    parser.add_argument('--early-stopping', type=int, default=5, help='Early stopping patience')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    
    # Other arguments
    parser.add_argument('--device', type=str, default='auto', help='Device (cuda/cpu/auto)')
    parser.add_argument('--mode', type=str, default='train', choices=['train', 'predict'],
                        help='Mode of operation')
    parser.add_argument('--model-path', type=str, default='models/resume_model.pth',
                        help='Path to save/load model')
    
    args = parser.parse_args()
    
    # Auto-select device
    if args.device == 'auto':
        args.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    print(f"Using device: {args.device}")
    
    # Set output path
    args.model_path = os.path.join(args.output_dir, 'resume_model.pth')
    
    if args.mode == 'train':
        train_model(args)
    else:
        predict_sample(args)


if __name__ == "__main__":
    main()
