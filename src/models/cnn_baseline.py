"""
CNN Baseline for Trajectory Prediction

Per supervisor: "CNN as 3rd baseline - GNN on a sequence becomes convolutional,
CNN is very simple, neural network window."

This is a simple 1D CNN that processes the input sequence as a window,
treating timesteps like a 1D spatial dimension.

Benefits:
- Simpler than LSTM (no recurrence, just sliding filters)
- Can capture local patterns efficiently
- Natural for "window-based" prediction
- Good comparison point before trying GNNs
"""

import torch
import torch.nn as nn
from typing import Optional


class CNNBaseline(nn.Module):
    """
    1D CNN for single-step trajectory prediction.
    
    Architecture:
    - Conv1D layers to extract temporal patterns
    - Global pooling to aggregate features
    - FC layers to predict next state
    """
    
    def __init__(
        self,
        input_size: int,
        seq_len: int,
        output_size: int,
        hidden_channels: int = 64,
        kernel_size: int = 3,
        num_layers: int = 3,
        dropout: float = 0.2
    ):
        super().__init__()
        
        self.input_size = input_size
        self.seq_len = seq_len
        self.output_size = output_size
        
        # Build conv layers
        layers = []
        in_channels = input_size
        
        for i in range(num_layers):
            out_channels = hidden_channels * (2 ** min(i, 2))  # 64, 128, 256, 256...
            layers.extend([
                nn.Conv1d(in_channels, out_channels, kernel_size, padding=kernel_size//2),
                nn.BatchNorm1d(out_channels),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            in_channels = out_channels
        
        self.conv_layers = nn.Sequential(*layers)
        
        # Global pooling + FC
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_channels, hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, output_size)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input sequence (batch, seq_len, input_size)
        
        Returns:
            pred: Predicted next state (batch, output_size)
        """
        # Conv1D expects (batch, channels, length)
        x = x.permute(0, 2, 1)  # (batch, input_size, seq_len)
        
        # Apply conv layers
        x = self.conv_layers(x)  # (batch, hidden, seq_len)
        
        # Global pooling
        x = self.global_pool(x).squeeze(-1)  # (batch, hidden)
        
        # FC prediction
        pred = self.fc(x)  # (batch, output_size)
        
        return pred


class CNNSeq2Seq(nn.Module):
    """
    CNN for multi-step trajectory prediction.
    
    Uses Conv1D encoder + FC decoder to predict H future steps.
    Simpler than LSTM Seq2Seq, provides a good baseline comparison.
    """
    
    def __init__(
        self,
        input_size: int,
        seq_len: int,
        output_size: int,
        horizon: int,
        hidden_channels: int = 64,
        kernel_size: int = 3,
        num_layers: int = 3,
        dropout: float = 0.2
    ):
        super().__init__()
        
        self.input_size = input_size
        self.seq_len = seq_len
        self.output_size = output_size
        self.horizon = horizon
        
        # Encoder: Conv layers
        encoder_layers = []
        in_channels = input_size
        
        for i in range(num_layers):
            out_channels = hidden_channels * (2 ** min(i, 2))
            encoder_layers.extend([
                nn.Conv1d(in_channels, out_channels, kernel_size, padding=kernel_size//2),
                nn.BatchNorm1d(out_channels),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            in_channels = out_channels
        
        self.encoder = nn.Sequential(*encoder_layers)
        self.encoder_out_channels = in_channels
        
        # Decoder: FC layers to predict all H steps at once
        self.decoder = nn.Sequential(
            nn.Linear(in_channels * seq_len, hidden_channels * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels * 2, hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, horizon * output_size)
        )
    
    def forward(
        self,
        x: torch.Tensor,
        target: Optional[torch.Tensor] = None,
        teacher_forcing_ratio: float = 0.0
    ) -> torch.Tensor:
        """
        Args:
            x: Input sequence (batch, seq_len, input_size)
            target: Not used (for API compatibility with Seq2Seq)
            teacher_forcing_ratio: Not used
        
        Returns:
            pred: Predicted trajectory (batch, horizon, output_size)
        """
        batch_size = x.shape[0]
        
        # Encode
        x = x.permute(0, 2, 1)  # (batch, input_size, seq_len)
        encoded = self.encoder(x)  # (batch, hidden, seq_len)
        
        # Flatten for decoder
        encoded_flat = encoded.reshape(batch_size, -1)  # (batch, hidden * seq_len)
        
        # Decode all steps at once
        decoded = self.decoder(encoded_flat)  # (batch, horizon * output_size)
        
        # Reshape to (batch, horizon, output_size)
        pred = decoded.reshape(batch_size, self.horizon, self.output_size)
        
        return pred


class DilatedCNNSeq2Seq(nn.Module):
    """
    Dilated CNN for multi-step prediction.
    
    Uses dilated convolutions to capture longer-range dependencies
    without increasing kernel size. This helps with the "long history"
    problem the supervisor mentioned.
    
    Similar to WaveNet architecture used for audio generation.
    """
    
    def __init__(
        self,
        input_size: int,
        seq_len: int,
        output_size: int,
        horizon: int,
        hidden_channels: int = 64,
        kernel_size: int = 3,
        num_layers: int = 4,
        dropout: float = 0.2
    ):
        super().__init__()
        
        self.input_size = input_size
        self.seq_len = seq_len
        self.output_size = output_size
        self.horizon = horizon
        
        # Initial projection
        self.input_proj = nn.Conv1d(input_size, hidden_channels, 1)
        
        # Dilated conv layers with exponentially increasing dilation
        self.conv_layers = nn.ModuleList()
        self.norm_layers = nn.ModuleList()
        
        for i in range(num_layers):
            dilation = 2 ** i  # 1, 2, 4, 8, ...
            padding = (kernel_size - 1) * dilation // 2
            
            self.conv_layers.append(
                nn.Conv1d(hidden_channels, hidden_channels, kernel_size,
                         dilation=dilation, padding=padding)
            )
            self.norm_layers.append(nn.BatchNorm1d(hidden_channels))
        
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.ReLU()
        
        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(hidden_channels * seq_len, hidden_channels * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels * 2, horizon * output_size)
        )
    
    def forward(
        self,
        x: torch.Tensor,
        target: Optional[torch.Tensor] = None,
        teacher_forcing_ratio: float = 0.0
    ) -> torch.Tensor:
        batch_size = x.shape[0]
        
        # (batch, seq_len, features) -> (batch, features, seq_len)
        x = x.permute(0, 2, 1)
        
        # Initial projection
        x = self.input_proj(x)
        
        # Dilated conv layers with residual connections
        for conv, norm in zip(self.conv_layers, self.norm_layers):
            residual = x
            x = conv(x)
            x = norm(x)
            x = self.activation(x)
            x = self.dropout(x)
            x = x + residual  # Residual connection
        
        # Flatten and decode
        x = x.reshape(batch_size, -1)
        x = self.decoder(x)
        
        return x.reshape(batch_size, self.horizon, self.output_size)


if __name__ == "__main__":
    # Quick test
    batch_size = 32
    seq_len = 10
    input_size = 7
    output_size = 7
    horizon = 6
    
    # Test single-step CNN
    model = CNNBaseline(input_size, seq_len, output_size)
    x = torch.randn(batch_size, seq_len, input_size)
    y = model(x)
    print(f"CNNBaseline: {x.shape} -> {y.shape}")
    
    # Test multi-step CNN
    model = CNNSeq2Seq(input_size, seq_len, output_size, horizon)
    y = model(x)
    print(f"CNNSeq2Seq: {x.shape} -> {y.shape}")
    
    # Test dilated CNN
    model = DilatedCNNSeq2Seq(input_size, seq_len, output_size, horizon)
    y = model(x)
    print(f"DilatedCNNSeq2Seq: {x.shape} -> {y.shape}")
    
    # Parameter counts
    for name, m in [("CNNBaseline", CNNBaseline(input_size, seq_len, output_size)),
                    ("CNNSeq2Seq", CNNSeq2Seq(input_size, seq_len, output_size, horizon)),
                    ("DilatedCNN", DilatedCNNSeq2Seq(input_size, seq_len, output_size, horizon))]:
        params = sum(p.numel() for p in m.parameters())
        print(f"{name}: {params:,} parameters")
