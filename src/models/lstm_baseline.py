"""
LSTM Baseline Model for maritime trajectory prediction.
"""

import torch
import torch.nn as nn
from typing import Optional


class LSTMBaseline(nn.Module):
    """
    LSTM-based sequence-to-one model for trajectory prediction.
    
    Takes a sequence of features and predicts the next timestep's values.
    
    Args:
        input_size: Number of input features per timestep
        hidden_size: LSTM hidden state dimension
        num_layers: Number of LSTM layers
        output_size: Number of output targets
        dropout: Dropout probability (applied between LSTM layers if num_layers > 1)
    """
    
    def __init__(
        self,
        input_size: int = 7,
        hidden_size: int = 64,
        num_layers: int = 2,
        output_size: int = 5,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.output_size = output_size
        
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        
        # Output projection: from hidden state to predictions
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, output_size)
        )
    
    def forward(
        self,
        x: torch.Tensor,
        h0: Optional[torch.Tensor] = None,
        c0: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, input_size)
            h0: Optional initial hidden state
            c0: Optional initial cell state
        
        Returns:
            Predictions of shape (batch_size, output_size)
        """
        batch_size = x.size(0)
        
        # Initialize hidden states if not provided
        if h0 is None or c0 is None:
            h0 = torch.zeros(self.num_layers, batch_size, self.hidden_size, device=x.device)
            c0 = torch.zeros(self.num_layers, batch_size, self.hidden_size, device=x.device)
        
        # LSTM forward
        lstm_out, (hn, cn) = self.lstm(x, (h0, c0))
        
        # Use the last timestep's output
        last_output = lstm_out[:, -1, :]  # (batch_size, hidden_size)
        
        # Project to output
        predictions = self.fc(last_output)  # (batch_size, output_size)
        
        return predictions
    
    def count_parameters(self) -> int:
        """Count the number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def create_lstm_model(
    input_size: int = 7,
    hidden_size: int = 64,
    num_layers: int = 2,
    output_size: int = 5,
    dropout: float = 0.1
) -> LSTMBaseline:
    """
    Factory function to create an LSTM model.
    
    Args:
        input_size: Number of input features
        hidden_size: LSTM hidden dimension
        num_layers: Number of LSTM layers
        output_size: Number of outputs
        dropout: Dropout rate
    
    Returns:
        LSTMBaseline model
    """
    model = LSTMBaseline(
        input_size=input_size,
        hidden_size=hidden_size,
        num_layers=num_layers,
        output_size=output_size,
        dropout=dropout
    )
    return model


if __name__ == "__main__":
    # Quick test
    model = create_lstm_model()
    print(f"Model parameters: {model.count_parameters():,}")
    
    # Test forward pass
    batch_size = 32
    seq_len = 10
    x = torch.randn(batch_size, seq_len, 7)
    y = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {y.shape}")
