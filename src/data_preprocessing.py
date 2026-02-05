"""
Data Preprocessing Module for Resume Classification
Handles text cleaning, tokenization, and dataset preparation for RNN model.
"""

import re
import pandas as pd
import numpy as np
from collections import Counter
from typing import List, Tuple, Dict
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


class ResumePreprocessor:
    """Preprocesses resume text data for RNN classification."""
    
    def __init__(self, max_vocab_size: int = 10000, max_sequence_length: int = 500):
        """
        Initialize the preprocessor.
        
        Args:
            max_vocab_size: Maximum vocabulary size
            max_sequence_length: Maximum sequence length for padding/truncating
        """
        self.max_vocab_size = max_vocab_size
        self.max_sequence_length = max_sequence_length
        self.word_to_idx = {}
        self.idx_to_word = {}
        self.vocab_size = 0
        self.label_encoder = LabelEncoder()
        self.num_classes = 0
        
    def clean_text(self, text: str) -> str:
        """
        Clean resume text by removing special characters and normalizing.
        
        Args:
            text: Raw resume text
            
        Returns:
            Cleaned text string
        """
        if not isinstance(text, str):
            return ""
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        
        # Remove phone numbers (various formats)
        text = re.sub(r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b', '', text)
        text = re.sub(r'\b\d{10}\b', '', text)
        
        # Remove special characters but keep spaces and alphanumeric
        text = re.sub(r'[^a-zA-Z0-9\s]', ' ', text)
        
        # Remove multiple spaces
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def tokenize(self, text: str) -> List[str]:
        """
        Tokenize text into words.
        
        Args:
            text: Text string
            
        Returns:
            List of tokens
        """
        return text.split()
    
    def build_vocabulary(self, texts: List[str]):
        """
        Build vocabulary from a list of texts.
        
        Args:
            texts: List of text strings
        """
        # Count word frequencies
        word_counts = Counter()
        for text in texts:
            cleaned_text = self.clean_text(text)
            tokens = self.tokenize(cleaned_text)
            word_counts.update(tokens)
        
        # Keep most common words
        most_common = word_counts.most_common(self.max_vocab_size - 2)  # Reserve 0 for padding, 1 for unknown
        
        # Create word to index mapping
        self.word_to_idx = {'<PAD>': 0, '<UNK>': 1}
        self.idx_to_word = {0: '<PAD>', 1: '<UNK>'}
        
        for idx, (word, _) in enumerate(most_common, start=2):
            self.word_to_idx[word] = idx
            self.idx_to_word[idx] = word
        
        self.vocab_size = len(self.word_to_idx)
        
    def text_to_indices(self, text: str) -> List[int]:
        """
        Convert text to list of indices.
        
        Args:
            text: Text string
            
        Returns:
            List of word indices
        """
        cleaned_text = self.clean_text(text)
        tokens = self.tokenize(cleaned_text)
        
        indices = []
        for token in tokens:
            if token in self.word_to_idx:
                indices.append(self.word_to_idx[token])
            else:
                indices.append(self.word_to_idx['<UNK>'])
        
        return indices
    
    def pad_sequence(self, indices: List[int]) -> List[int]:
        """
        Pad or truncate sequence to max length.
        
        Args:
            indices: List of word indices
            
        Returns:
            Padded/truncated list of indices
        """
        if len(indices) > self.max_sequence_length:
            return indices[:self.max_sequence_length]
        else:
            return indices + [self.word_to_idx['<PAD>']] * (self.max_sequence_length - len(indices))
    
    def encode_labels(self, labels: List[str]):
        """
        Fit label encoder on categories.
        
        Args:
            labels: List of category labels
        """
        self.label_encoder.fit(labels)
        self.num_classes = len(self.label_encoder.classes_)
    
    def preprocess_dataframe(self, df: pd.DataFrame, text_column: str = 'Resume', 
                             label_column: str = 'Category') -> Tuple[np.ndarray, np.ndarray]:
        """
        Preprocess entire dataframe.
        
        Args:
            df: DataFrame with resume data
            text_column: Name of column containing resume text
            label_column: Name of column containing category labels
            
        Returns:
            Tuple of (texts, labels)
        """
        # Build vocabulary
        self.build_vocabulary(df[text_column].tolist())
        
        # Encode labels
        self.encode_labels(df[label_column].tolist())
        
        # Convert texts to padded sequences
        texts = []
        labels = []
        
        for _, row in df.iterrows():
            indices = self.text_to_indices(row[text_column])
            padded_indices = self.pad_sequence(indices)
            texts.append(padded_indices)
            labels.append(self.label_encoder.transform([row[label_column]])[0])
        
        return np.array(texts), np.array(labels)


class ResumeDataset(Dataset):
    """PyTorch Dataset for Resume Classification."""
    
    def __init__(self, texts: np.ndarray, labels: np.ndarray):
        """
        Initialize dataset.
        
        Args:
            texts: numpy array of text indices
            labels: numpy array of labels
        """
        self.texts = torch.tensor(texts, dtype=torch.long)
        self.labels = torch.tensor(labels, dtype=torch.long)
    
    def __len__(self) -> int:
        """Return dataset length."""
        return len(self.labels)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get item by index."""
        return self.texts[idx], self.labels[idx]


def load_and_split_data(data_path: str, test_size: float = 0.2, 
                        val_size: float = 0.1, random_state: int = 42,
                        text_column: str = 'Resume_str', label_column: str = 'Category') -> Tuple:
    """
    Load dataset and split into train, validation, and test sets.
    
    Args:
        data_path: Path to the CSV file
        test_size: Proportion for test set
        val_size: Proportion for validation set from training data
        random_state: Random seed for reproducibility
        
    Returns:
        Tuple of (train_dataset, val_dataset, test_dataset, preprocessor)
    """
    # Load data
    df = pd.read_csv(data_path)
    print(f"Loaded {len(df)} resumes")
    print(f"Categories: {df['Category'].nunique()}")
    print(f"\nCategory distribution:\n{df['Category'].value_counts().head(10)}")
    
    # Initialize preprocessor
    preprocessor = ResumePreprocessor(max_vocab_size=10000, max_sequence_length=500)
    
    # Preprocess data
    texts, labels = preprocessor.preprocess_dataframe(df, text_column=text_column, label_column=label_column)
    print(f"\nVocabulary size: {preprocessor.vocab_size}")
    print(f"Number of classes: {preprocessor.num_classes}")
    print(f"Text shape: {texts.shape}")
    print(f"Labels shape: {labels.shape}")
    
    # First split: train+val and test
    # Use stratification only if we have enough samples per class
    min_class_count = min(pd.Series(labels).value_counts())
    use_stratify = min_class_count >= 2 and len(np.unique(labels)) <= min_class_count
    
    if use_stratify:
        X_train_val, X_test, y_train_val, y_test = train_test_split(
            texts, labels, test_size=test_size, random_state=random_state, stratify=labels
        )
    else:
        X_train_val, X_test, y_train_val, y_test = train_test_split(
            texts, labels, test_size=test_size, random_state=random_state
        )
    
    # Second split: train and val
    val_ratio = val_size / (1 - test_size)
    min_class_train_count = min(pd.Series(y_train_val).value_counts())
    use_stratify_val = min_class_train_count >= 2 and len(np.unique(y_train_val)) <= min_class_train_count
    
    if use_stratify_val:
        X_train, X_val, y_train, y_val = train_test_split(
            X_train_val, y_train_val, test_size=val_ratio, random_state=random_state, stratify=y_train_val
        )
    else:
        X_train, X_val, y_train, y_val = train_test_split(
            X_train_val, y_train_val, test_size=val_ratio, random_state=random_state
        )
    
    print(f"\nTrain set size: {len(X_train)}")
    print(f"Validation set size: {len(X_val)}")
    print(f"Test set size: {len(X_test)}")
    
    # Create datasets
    train_dataset = ResumeDataset(X_train, y_train)
    val_dataset = ResumeDataset(X_val, y_val)
    test_dataset = ResumeDataset(X_test, y_test)
    
    return train_dataset, val_dataset, test_dataset, preprocessor


if __name__ == "__main__":
    # Test preprocessing
    print("Testing preprocessing module...")
    sample_text = "Experienced software developer with Python, Machine Learning, and Deep Learning skills."
    preprocessor = ResumePreprocessor()
    cleaned = preprocessor.clean_text(sample_text)
    print(f"Original: {sample_text}")
    print(f"Cleaned: {cleaned}")
