"""
LSTM Encoder-Decoder (Seq2Seq) Model for multi-step maritime trajectory prediction.

Architecture:
- Encoder: LSTM that processes the input sequence and produces context
- Decoder: LSTM that generates H future predictions autoregressively
"""

import torch
import torch.nn as nn
from typing import Optional, Tuple


class LSTMSeq2Seq(nn.Module):
    """
    LSTM Encoder-Decoder for multi-step trajectory prediction.
    
    Args:
        input_size: Number of input features per timestep
        hidden_size: LSTM hidden state dimension
        num_layers: Number of LSTM layers
        output_size: Number of output targets per timestep
        dropout: Dropout probability
        horizon: Number of future steps to predict
    """
    
    def __init__(
        self,
        input_size: int = 7,
        hidden_size: int = 64,
        num_layers: int = 2,
        output_size: int = 5,
        dropout: float = 0.1,
        horizon: int = 6
    ):
        super().__init__()
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.output_size = output_size
        self.horizon = horizon
        
        # Encoder LSTM
        self.encoder = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        
        # Decoder LSTM
        # Input to decoder: previous output (output_size) 
        self.decoder = nn.LSTM(
            input_size=output_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        
        # Output projection
        self.output_fc = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, output_size)
        )
        
        # Project last encoder input to decoder input dimension
        # This creates the initial decoder input from the last known state
        self.input_projection = nn.Linear(input_size, output_size)
    
    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Encode the input sequence.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, input_size)
        
        Returns:
            Tuple of (hidden_state, cell_state) for decoder initialization
        """
        _, (h_n, c_n) = self.encoder(x)
        return h_n, c_n
    
    def decode_step(
        self,
        decoder_input: torch.Tensor,
        hidden: torch.Tensor,
        cell: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Perform a single decoder step.
        
        Args:
            decoder_input: Input to decoder (batch_size, 1, output_size)
            hidden: Hidden state (num_layers, batch_size, hidden_size)
            cell: Cell state (num_layers, batch_size, hidden_size)
        
        Returns:
            Tuple of (output, new_hidden, new_cell)
        """
        decoder_out, (h_n, c_n) = self.decoder(decoder_input, (hidden, cell))
        output = self.output_fc(decoder_out)  # (batch_size, 1, output_size)
        return output, h_n, c_n
    
    def forward(
        self,
        x: torch.Tensor,
        y: Optional[torch.Tensor] = None,
        teacher_forcing_ratio: float = 0.0
    ) -> torch.Tensor:
        """
        Forward pass with optional teacher forcing.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, input_size)
            y: Target tensor of shape (batch_size, horizon, output_size)
               Required for teacher forcing during training
            teacher_forcing_ratio: Probability of using ground truth as next input
                                   0.0 = fully autoregressive (inference)
                                   1.0 = full teacher forcing (training)
        
        Returns:
            Predictions of shape (batch_size, horizon, output_size)
        """
        batch_size = x.size(0)
        device = x.device
        
        # Encode
        h_n, c_n = self.encode(x)
        
        # Initialize decoder input from last known position
        # Input features: [lon, lat, course_sin, course_cos, head_sin, head_cos, speed]
        # Output features: [lon, lat, speed, sin_course, cos_course]
        # Extract in correct order: indices [0, 1, 6, 2, 3]
        last_input_lon = x[:, -1, 0:1]      # lon
        last_input_lat = x[:, -1, 1:2]      # lat
        last_input_speed = x[:, -1, 6:7]    # speed
        last_input_course_sin = x[:, -1, 2:3]  # course_sin
        last_input_course_cos = x[:, -1, 3:4]  # course_cos
        
        last_input = torch.cat([
            last_input_lon,
            last_input_lat,
            last_input_speed,
            last_input_course_sin,
            last_input_course_cos
        ], dim=1)  # (batch_size, output_size)
        
        decoder_input = last_input.unsqueeze(1)  # (batch_size, 1, output_size)
        
        # Storage for outputs
        outputs = torch.zeros(batch_size, self.horizon, self.output_size, device=device)
        
        hidden, cell = h_n, c_n
        
        for t in range(self.horizon):
            # Decode one step
            output, hidden, cell = self.decode_step(decoder_input, hidden, cell)
            outputs[:, t:t+1, :] = output
            
            # Determine next input
            if y is not None and torch.rand(1).item() < teacher_forcing_ratio:
                # Teacher forcing: use ground truth
                decoder_input = y[:, t:t+1, :]
            else:
                # Autoregressive: use model's own prediction
                decoder_input = output
        
        return outputs
    
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """
        Inference mode: fully autoregressive prediction.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, input_size)
        
        Returns:
            Predictions of shape (batch_size, horizon, output_size)
        """
        self.eval()
        with torch.no_grad():
            return self.forward(x, y=None, teacher_forcing_ratio=0.0)
    
    def count_parameters(self) -> int:
        """Count the number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def create_seq2seq_model(
    input_size: int = 7,
    hidden_size: int = 64,
    num_layers: int = 2,
    output_size: int = 5,
    dropout: float = 0.1,
    horizon: int = 6
) -> LSTMSeq2Seq:
    """Factory function to create an LSTM Seq2Seq model."""
    return LSTMSeq2Seq(
        input_size=input_size,
        hidden_size=hidden_size,
        num_layers=num_layers,
        output_size=output_size,
        dropout=dropout,
        horizon=horizon
    )


if __name__ == "__main__":
    # Quick test
    print("Testing LSTM Seq2Seq Model...")
    
    batch_size = 32
    seq_len = 10
    horizon = 6
    input_size = 7
    output_size = 5
    
    model = create_seq2seq_model(
        input_size=input_size,
        hidden_size=64,
        num_layers=2,
        output_size=output_size,
        horizon=horizon
    )
    
    print(f"Model parameters: {model.count_parameters():,}")
    
    # Test forward pass with teacher forcing (training mode)
    x = torch.randn(batch_size, seq_len, input_size)
    y = torch.randn(batch_size, horizon, output_size)
    
    model.train()
    out_tf = model(x, y=y, teacher_forcing_ratio=1.0)
    print(f"Training (teacher forcing) - Input: {x.shape}, Output: {out_tf.shape}")
    
    # Test forward pass without teacher forcing (inference mode)
    model.eval()
    out_ar = model.predict(x)
    print(f"Inference (autoregressive) - Input: {x.shape}, Output: {out_ar.shape}")
    
    print("Test passed!")
