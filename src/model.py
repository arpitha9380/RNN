"""
RNN Model Architecture for Resume Classification
Implements various RNN variants (LSTM, GRU) for text classification.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class AttentionLayer(nn.Module):
    """Self-Attention mechanism for better text representation."""
    
    def __init__(self, hidden_dim: int, bidirectional: bool = False):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.bidirectional = bidirectional
        self.attention = nn.Linear(hidden_dim, 1)
    
    def forward(self, lstm_output: torch.Tensor) -> torch.Tensor:
        """
        Apply attention to LSTM output.
        
        Args:
            lstm_output: Tensor of shape (batch, seq_len, hidden_dim * num_directions)
            
        Returns:
            Attention-weighted output
        """
        if self.bidirectional:
            # Split bidirectional output into forward and backward
            forward_out = lstm_output[:, :, :self.hidden_dim]  # (batch, seq_len, hidden_dim)
            backward_out = lstm_output[:, :, self.hidden_dim:]  # (batch, seq_len, hidden_dim)
            
            # Apply attention to each direction
            forward_attention = self.attention(forward_out)  # (batch, seq_len, 1)
            backward_attention = self.attention(backward_out)  # (batch, seq_len, 1)
            
            forward_weights = F.softmax(forward_attention, dim=1)
            backward_weights = F.softmax(backward_attention, dim=1)
            
            forward_context = torch.sum(forward_weights * forward_out, dim=1)  # (batch, hidden_dim)
            backward_context = torch.sum(backward_weights * backward_out, dim=1)  # (batch, hidden_dim)
            
            # Concatenate contexts
            context = torch.cat([forward_context, backward_context], dim=1)  # (batch, hidden_dim*2)
        else:
            # lstm_output shape: (batch, seq_len, hidden_dim)
            attention_scores = self.attention(lstm_output)  # (batch, seq_len, 1)
            attention_weights = F.softmax(attention_scores, dim=1)  # (batch, seq_len, 1)
            context = torch.sum(attention_weights * lstm_output, dim=1)  # (batch, hidden_dim)
        
        return context


class ResumeClassifierRNN(nn.Module):
    """
    RNN-based Resume Classifier with LSTM/GRU and optional attention.
    """
    
    def __init__(self, vocab_size: int, embedding_dim: int, hidden_dim: int,
                 num_classes: int, num_layers: int = 2, dropout: float = 0.3,
                 use_attention: bool = True, rnn_type: str = 'lstm',
                 bidirectional: bool = True):
        """
        Initialize the RNN classifier.
        
        Args:
            vocab_size: Size of vocabulary
            embedding_dim: Dimension of word embeddings
            hidden_dim: Dimension of RNN hidden states
            num_classes: Number of output classes
            num_layers: Number of RNN layers
            dropout: Dropout rate
            use_attention: Whether to use attention mechanism
            rnn_type: Type of RNN ('lstm' or 'gru')
            bidirectional: Whether to use bidirectional RNN
        """
        super().__init__()
        
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.num_layers = num_layers
        self.use_attention = use_attention
        self.bidirectional = bidirectional
        self.rnn_type = rnn_type
        
        # Embedding layer
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
            padding_idx=0  # PAD token
        )
        
        # RNN layer
        rnn_dropout = dropout if num_layers > 1 else 0.0
        if rnn_type.lower() == 'lstm':
            self.rnn = nn.LSTM(
                input_size=embedding_dim,
                hidden_size=hidden_dim,
                num_layers=num_layers,
                batch_first=True,
                dropout=rnn_dropout,
                bidirectional=bidirectional
            )
        elif rnn_type.lower() == 'gru':
            self.rnn = nn.GRU(
                input_size=embedding_dim,
                hidden_size=hidden_dim,
                num_layers=num_layers,
                batch_first=True,
                dropout=rnn_dropout,
                bidirectional=bidirectional
            )
        else:
            raise ValueError(f"Unsupported RNN type: {rnn_type}")
        
        # Attention layer
        if use_attention:
            self.attention = AttentionLayer(hidden_dim, bidirectional)
        
        # Dropout layer
        self.dropout = nn.Dropout(dropout)
        
        # Output layers
        rnn_output_dim = hidden_dim * 2 if bidirectional else hidden_dim
        self.fc1 = nn.Linear(rnn_output_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, num_classes)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the model.
        
        Args:
            x: Input tensor of shape (batch, seq_len)
            
        Returns:
            Output tensor of shape (batch, num_classes)
        """
        # Embedding
        embedded = self.embedding(x)  # (batch, seq_len, embedding_dim)
        
        # RNN
        if self.rnn_type.lower() == 'lstm':
            rnn_output, (hidden, cell) = self.rnn(embedded)
        else:
            rnn_output, hidden = self.rnn(embedded)
        
        # Apply attention
        if self.use_attention:
            # rnn_output shape: (batch, seq_len, hidden_dim*2)
            context = self.attention(rnn_output)
        else:
            # Use last hidden state
            if self.bidirectional:
                # Concatenate forward and backward final hidden states
                hidden = torch.cat((hidden[-2, :, :], hidden[-1, :, :]), dim=1)
            else:
                hidden = hidden[-1, :, :]
            context = hidden
        
        # Apply dropout
        context = self.dropout(context)
        
        # Fully connected layers
        out = F.relu(self.fc1(context))
        out = self.dropout(out)
        out = self.fc2(out)
        
        return out
    
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """
        Get predictions from the model.
        
        Args:
            x: Input tensor
            
        Returns:
            Predicted class indices
        """
        with torch.no_grad():
            logits = self.forward(x)
            predictions = torch.argmax(logits, dim=1)
        return predictions
    
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """
        Get probability predictions from the model.
        
        Args:
            x: Input tensor
            
        Returns:
            Class probabilities
        """
        with torch.no_grad():
            logits = self.forward(x)
            probabilities = F.softmax(logits, dim=1)
        return probabilities


class CNNTextClassifier(nn.Module):
    """
    CNN-based Text Classifier as an alternative to RNN.
    Often performs better and faster for text classification.
    """
    
    def __init__(self, vocab_size: int, embedding_dim: int, num_classes: int,
                 num_filters: int = 100, filter_sizes: list = None, dropout: float = 0.5):
        """
        Initialize the CNN classifier.
        
        Args:
            vocab_size: Size of vocabulary
            embedding_dim: Dimension of word embeddings
            num_classes: Number of output classes
            num_filters: Number of filters per filter size
            filter_sizes: List of kernel sizes
            dropout: Dropout rate
        """
        super().__init__()
        
        if filter_sizes is None:
            filter_sizes = [2, 3, 4, 5]
        
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
            padding_idx=0
        )
        
        # Convolutional layers
        self.convs = nn.ModuleList([
            nn.Conv1d(
                in_channels=embedding_dim,
                out_channels=num_filters,
                kernel_size=fs,
                stride=1
            )
            for fs in filter_sizes
        ])
        
        self.dropout = nn.Dropout(dropout)
        
        # Fully connected layer
        fc_input_dim = num_filters * len(filter_sizes)
        self.fc = nn.Linear(fc_input_dim, num_classes)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the CNN model.
        
        Args:
            x: Input tensor of shape (batch, seq_len)
            
        Returns:
            Output tensor of shape (batch, num_classes)
        """
        # Embedding: (batch, seq_len) -> (batch, seq_len, embedding_dim)
        embedded = self.embedding(x)
        
        # Conv1d expects (batch, channels, seq_len)
        embedded = embedded.permute(0, 2, 1)
        
        # Apply convolutions and max pooling
        conv_outputs = []
        for conv in self.convs:
            conv_out = F.relu(conv(embedded))  # (batch, num_filters, seq_len - kernel_size + 1)
            pooled = F.max_pool1d(conv_out, conv_out.size(2)).squeeze(2)  # (batch, num_filters)
            conv_outputs.append(pooled)
        
        # Concatenate all pooled outputs
        concat = torch.cat(conv_outputs, dim=1)  # (batch, num_filters * len(filter_sizes))
        
        # Apply dropout
        concat = self.dropout(concat)
        
        # Fully connected layer
        out = self.fc(concat)
        
        return out


if __name__ == "__main__":
    # Test models
    print("Testing ResumeClassifierRNN...")
    rnn_model = ResumeClassifierRNN(
        vocab_size=10000,
        embedding_dim=128,
        hidden_dim=256,
        num_classes=24,
        num_layers=2,
        use_attention=True
    )
    
    # Dummy input
    batch_size = 4
    seq_length = 100
    dummy_input = torch.randint(1, 10000, (batch_size, seq_length))
    
    output = rnn_model(dummy_input)
    print(f"Input shape: {dummy_input.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Expected: ({batch_size}, {24})")
    
    print("\nTesting CNNTextClassifier...")
    cnn_model = CNNTextClassifier(
        vocab_size=10000,
        embedding_dim=128,
        num_classes=24
    )
    
    output = cnn_model(dummy_input)
    print(f"Output shape: {output.shape}")
