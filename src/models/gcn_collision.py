"""
Graph Convolutional Network (GCN) for maritime collision prediction.

Architecture:
- Pure PyTorch implementation (no torch_geometric dependency)
- GCN layers with symmetric normalization: H' = σ(D̃^{-1/2} Ã D̃^{-1/2} H W)
- Node-level classification: each node → {safe, warning, collision}
- Graph-level classification: global readout → binary collision prediction

Based on: Kipf & Welling, "Semi-Supervised Classification with Graph
Convolutional Networks", ICLR 2017.

Supervisor guidance (Prof. Buscaldi):
- GCN preferred over GAT for this task
- Per-node classification: safe / maybe-collision / collision
- Graph-level score from GNN matrix
- Virtual nodes from LSTM-predicted positions
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional


# ═══════════════════════════════════════════════════════════════════════
# GCN Layer
# ═══════════════════════════════════════════════════════════════════════

class GCNLayer(nn.Module):
    """
    Single Graph Convolutional Layer.
    
    Implements: H' = σ(Â · H · W + b)
    where Â = D̃^{-1/2} Ã D̃^{-1/2} (precomputed normalized adjacency)
    
    Args:
        in_features: Input feature dimension
        out_features: Output feature dimension
        bias: Whether to add bias
    """
    
    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=bias)
        nn.init.xavier_uniform_(self.linear.weight)
        if bias:
            nn.init.zeros_(self.linear.bias)
    
    def forward(self, H: torch.Tensor, A_hat: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            H: Node feature matrix (num_nodes, in_features)
            A_hat: Normalized adjacency matrix (num_nodes, num_nodes)
        
        Returns:
            Updated node features (num_nodes, out_features)
        """
        # Transform features, then aggregate with neighbors
        support = self.linear(H)          # (N, out_features)
        output = torch.mm(A_hat, support)  # (N, out_features)
        return output


# ═══════════════════════════════════════════════════════════════════════
# Collision GCN Model
# ═══════════════════════════════════════════════════════════════════════

class CollisionGCN(nn.Module):
    """
    Multi-layer GCN for collision prediction on vessel trajectory graphs.
    
    Provides two classification heads:
    1. Node-level: Per-node classification {0: safe, 1: warning, 2: collision}
    2. Graph-level: Binary collision prediction via mean-pooling readout
    
    Graph structure (2 vessels × (k_obs + H_pred) nodes each):
    - Temporal edges:   consecutive time steps within same vessel
    - Cross-vessel edges: same time step between two vessels
    - Self-loops:       every node
    
    Args:
        node_feat_dim: Number of input features per node
        hidden_dim: Hidden layer dimension
        num_gcn_layers: Number of GCN layers (depth)
        num_node_classes: Number of node classification categories
        dropout: Dropout probability
    """
    
    def __init__(
        self,
        node_feat_dim: int = 8,
        hidden_dim: int = 64,
        num_gcn_layers: int = 3,
        num_node_classes: int = 3,
        dropout: float = 0.3
    ):
        super().__init__()
        
        self.node_feat_dim = node_feat_dim
        self.hidden_dim = hidden_dim
        self.num_gcn_layers = num_gcn_layers
        self.num_node_classes = num_node_classes
        self.dropout = dropout
        
        # GCN layers
        self.gcn_layers = nn.ModuleList()
        self.gcn_layers.append(GCNLayer(node_feat_dim, hidden_dim))
        for _ in range(num_gcn_layers - 1):
            self.gcn_layers.append(GCNLayer(hidden_dim, hidden_dim))
        
        # Batch normalization per layer
        self.bn_layers = nn.ModuleList([
            nn.BatchNorm1d(hidden_dim) for _ in range(num_gcn_layers)
        ])
        
        # Node classification head
        self.node_classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_node_classes)
        )
        
        # Graph classification head (mean pooling → MLP → binary)
        self.graph_classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, hidden_dim // 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 4, 1)
        )
    
    def forward(
        self,
        X: torch.Tensor,
        A_hat: torch.Tensor,
        node_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through GCN.
        
        Args:
            X: Node features (num_nodes, node_feat_dim)
            A_hat: Normalized adjacency (num_nodes, num_nodes)
            node_mask: Optional mask for graph-level pooling (num_nodes,)
                       1.0 for nodes to include, 0.0 to exclude
        
        Returns:
            node_logits: (num_nodes, num_node_classes)
            graph_logit: (1,) — raw logit for binary collision
        """
        h = X
        
        for i, (gcn, bn) in enumerate(zip(self.gcn_layers, self.bn_layers)):
            h_in = h
            h = gcn(h, A_hat)
            h = bn(h)
            h = F.relu(h)
            # Residual connection (skip first layer since dims differ)
            if i > 0:
                h = h + h_in
            if i < self.num_gcn_layers - 1:
                h = F.dropout(h, p=self.dropout, training=self.training)
        
        # Node-level classification
        node_logits = self.node_classifier(h)  # (N, num_node_classes)
        
        # Graph-level classification via mean pooling
        if node_mask is not None:
            mask = node_mask.unsqueeze(1)  # (N, 1)
            graph_emb = (h * mask).sum(dim=0) / mask.sum()
        else:
            graph_emb = h.mean(dim=0)  # (hidden_dim,)
        
        graph_logit = self.graph_classifier(graph_emb)  # (1,)
        
        return node_logits, graph_logit
    
    def count_parameters(self) -> int:
        """Count trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ═══════════════════════════════════════════════════════════════════════
# Graph Utilities
# ═══════════════════════════════════════════════════════════════════════

def compute_normalized_adjacency(A: torch.Tensor) -> torch.Tensor:
    """
    Compute symmetric normalized adjacency: Â = D̃^{-1/2} Ã D̃^{-1/2}
    where Ã = A + I (self-loops already included in A for our graphs).
    
    Args:
        A: Adjacency matrix (num_nodes, num_nodes) with self-loops
    
    Returns:
        Normalized adjacency (num_nodes, num_nodes)
    """
    # Degree matrix
    D = A.sum(dim=1)  # (N,)
    
    # D^{-1/2}, handling zero degrees
    D_inv_sqrt = torch.zeros_like(D)
    nonzero = D > 0
    D_inv_sqrt[nonzero] = 1.0 / torch.sqrt(D[nonzero])
    
    # D^{-1/2} A D^{-1/2}
    D_mat = torch.diag(D_inv_sqrt)
    A_hat = D_mat @ A @ D_mat
    
    return A_hat


def build_adjacency_matrix(
    num_nodes_per_vessel: int,
    num_vessels: int = 2
) -> torch.Tensor:
    """
    Build adjacency matrix for a vessel-pair trajectory graph.
    
    Edge types:
    1. Self-loops: every node
    2. Temporal: consecutive time steps within same vessel
    3. Cross-vessel: same time step across vessels
    
    Node layout: [v1_t0, v1_t1, ..., v1_tN, v2_t0, v2_t1, ..., v2_tN]
    
    Args:
        num_nodes_per_vessel: k_obs + H_pred per vessel
        num_vessels: Number of vessels (default 2)
    
    Returns:
        Adjacency matrix (total_nodes, total_nodes)
    """
    N = num_nodes_per_vessel
    total = N * num_vessels
    A = torch.zeros(total, total)
    
    # Self-loops
    for i in range(total):
        A[i, i] = 1.0
    
    # Temporal edges within each vessel
    for v in range(num_vessels):
        offset = v * N
        for i in range(N - 1):
            A[offset + i, offset + i + 1] = 1.0
            A[offset + i + 1, offset + i] = 1.0
    
    # Cross-vessel edges at same time step
    for i in range(N):
        for v1 in range(num_vessels):
            for v2 in range(v1 + 1, num_vessels):
                idx1 = v1 * N + i
                idx2 = v2 * N + i
                A[idx1, idx2] = 1.0
                A[idx2, idx1] = 1.0
    
    return A


# ═══════════════════════════════════════════════════════════════════════
# Factory
# ═══════════════════════════════════════════════════════════════════════

def create_collision_gcn(
    node_feat_dim: int = 8,
    hidden_dim: int = 64,
    num_gcn_layers: int = 3,
    num_node_classes: int = 3,
    dropout: float = 0.3
) -> CollisionGCN:
    """Factory function to create a CollisionGCN model."""
    return CollisionGCN(
        node_feat_dim=node_feat_dim,
        hidden_dim=hidden_dim,
        num_gcn_layers=num_gcn_layers,
        num_node_classes=num_node_classes,
        dropout=dropout
    )


if __name__ == "__main__":
    # Quick test
    print("Testing CollisionGCN...")
    
    k_obs = 10
    H_pred = 6
    N = k_obs + H_pred   # nodes per vessel
    total = 2 * N         # total nodes
    feat_dim = 8
    
    model = create_collision_gcn(node_feat_dim=feat_dim, hidden_dim=64, num_gcn_layers=3)
    print(f"Parameters: {model.count_parameters():,}")
    
    # Build adjacency
    A = build_adjacency_matrix(N, num_vessels=2)
    A_hat = compute_normalized_adjacency(A)
    
    # Random node features
    X = torch.randn(total, feat_dim)
    
    # Forward pass
    node_logits, graph_logit = model(X, A_hat)
    
    print(f"Input:        X={X.shape}, A_hat={A_hat.shape}")
    print(f"Node logits:  {node_logits.shape}")
    print(f"Graph logit:  {graph_logit.shape}")
    print(f"Node preds:   {node_logits.argmax(dim=1).tolist()}")
    print(f"Graph pred:   {torch.sigmoid(graph_logit).item():.4f}")
    print("Test passed!")
