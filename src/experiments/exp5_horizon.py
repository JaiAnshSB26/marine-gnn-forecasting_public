"""
Experiment 5: Horizon Variation — MLP + GCN comparison at different horizons.

Tests how the number of predicted future positions (virtual nodes) affects
collision detection. Uses existing H=6 graphs but truncates to H=3, H=4.

Also runs MLP at each horizon for comparison.

Run with: python src/experiments/exp5_horizon.py
"""

import os
import sys
import json
import time
import copy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix
)

from src.models.gcn_collision import (
    CollisionGCN, build_adjacency_matrix, compute_normalized_adjacency
)
from src.train_gnn_collision import (
    load_graph_dataset, compute_class_weights, evaluate
)

GRAPH_DIR = os.path.join('data', 'processed', 'collision_graphs')


def truncate_graphs(graphs, new_horizon):
    """
    Truncate graphs from H=6 to a smaller horizon.
    
    Original graph: 2 vessels × (10 obs + 6 pred) = 32 nodes
    Truncated to H=h: 2 vessels × (10 obs + h pred) = 2*(10+h) nodes
    """
    k_obs = 10
    N_orig = k_obs + 6  # 16 nodes per vessel
    N_new = k_obs + new_horizon
    total_new = 2 * N_new
    
    truncated = []
    for g in graphs:
        feats = g['node_features'].numpy()
        
        # Extract vessel 1 and vessel 2 nodes
        v1_feats = feats[:N_orig][:N_new]  # first N_new of vessel 1
        v2_feats = feats[N_orig:][:N_new]  # first N_new of vessel 2
        new_feats = np.concatenate([v1_feats, v2_feats], axis=0)
        
        # Rebuild adjacency for new size
        A = build_adjacency_matrix(N_new, num_vessels=2)
        A_hat = compute_normalized_adjacency(A)
        
        # Truncate node labels
        old_labels = g['node_labels'].numpy()
        v1_labels = old_labels[:N_orig][:N_new]
        v2_labels = old_labels[N_orig:][:N_new]
        new_labels = np.concatenate([v1_labels, v2_labels])
        
        # Recompute graph label based on truncated future distances
        if 'distances' in g:
            distances = g['distances']
            future_dists = distances[k_obs:k_obs + new_horizon]
            graph_label = 1.0 if np.any(future_dists < 5000) else 0.0
        else:
            # Approximate from node labels
            future_labels = new_labels[k_obs:N_new]
            graph_label = 1.0 if np.any(future_labels > 0) else 0.0
        
        new_g = {
            'node_features': torch.tensor(new_feats, dtype=torch.float32),
            'adjacency': A,
            'A_hat': A_hat,
            'node_labels': torch.tensor(new_labels, dtype=torch.long),
            'graph_label': torch.tensor(graph_label, dtype=torch.float32),
            'k_obs': k_obs,
            'H_pred': new_horizon,
        }
        truncated.append(new_g)
    
    # Stats
    n_pos = sum(1 for g in truncated if g['graph_label'].item() == 1)
    print(f"  H={new_horizon}: {len(truncated)} graphs, {n_pos} pos ({n_pos/len(truncated)*100:.1f}%)")
    
    return truncated


def train_mlp_for_horizon(train_graphs, val_graphs, test_graphs, horizon,
                          max_epochs=60, patience=20, batch_size=64):
    """Train MLP baseline at a given horizon."""
    from src.experiments.exp1_baselines import CollisionMLP, extract_flat_features, oversample_arrays
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    X_train, y_train = extract_flat_features(train_graphs)
    X_val, y_val = extract_flat_features(val_graphs)
    X_test, y_test = extract_flat_features(test_graphs)
    
    X_train_os, y_train_os = oversample_arrays(X_train, y_train, target_ratio=0.4)
    
    input_dim = X_train.shape[1]
    model = CollisionMLP(input_dim=input_dim, hidden_dims=[128, 64], dropout=0.3).to(device)
    
    n_pos = y_train.sum()
    n_neg = len(y_train) - n_pos
    pos_weight = min(float(n_neg) / max(float(n_pos), 1), 3.0)
    
    optimizer = Adam(model.parameters(), lr=5e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=7)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], device=device))
    
    X_train_t = torch.tensor(X_train_os, device=device)
    y_train_t = torch.tensor(y_train_os, dtype=torch.float32, device=device)
    X_val_t = torch.tensor(X_val, device=device)
    X_test_t = torch.tensor(X_test, device=device)
    
    best_val_f1 = 0
    best_epoch = 0
    epochs_no_improve = 0
    best_state = None
    
    for epoch in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(len(X_train_t), device=device)
        for start in range(0, len(X_train_t), batch_size):
            idx = perm[start:start + batch_size]
            logits = model(X_train_t[idx])
            loss = criterion(logits, y_train_t[idx])
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        
        model.eval()
        with torch.no_grad():
            val_probs = torch.sigmoid(model(X_val_t)).cpu().numpy()
            val_preds = (val_probs >= 0.5).astype(int)
            val_f1 = f1_score(y_val, val_preds, zero_division=0)
        
        scheduler.step(val_f1)
        
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch
            epochs_no_improve = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            epochs_no_improve += 1
        
        if epochs_no_improve >= patience:
            break
    
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        test_probs = torch.sigmoid(model(X_test_t)).cpu().numpy()
        test_preds = (test_probs >= 0.5).astype(int)
    
    return {
        'f1': float(f1_score(y_test, test_preds, zero_division=0)),
        'auc': float(roc_auc_score(y_test, test_probs)) if len(np.unique(y_test)) > 1 else 0,
        'precision': float(precision_score(y_test, test_preds, zero_division=0)),
        'recall': float(recall_score(y_test, test_preds, zero_division=0)),
        'best_epoch': best_epoch,
    }


def main():
    print("="*70)
    print("  EXPERIMENT 5: Horizon Variation")
    print("="*70)
    
    train_graphs, val_graphs, test_graphs = load_graph_dataset(GRAPH_DIR)
    
    horizons = [3, 4, 6]  # H=6 is original
    results = {}
    
    for H in horizons:
        print(f"\n{'─'*60}")
        print(f"  Horizon H={H}")
        print(f"{'─'*60}")
        
        if H < 6:
            print("  Truncating graphs...")
            train_h = truncate_graphs(train_graphs, H)
            val_h = truncate_graphs(val_graphs, H)
            test_h = truncate_graphs(test_graphs, H)
        else:
            train_h, val_h, test_h = train_graphs, val_graphs, test_graphs
        
        # MLP at this horizon
        print(f"\n  Training MLP (H={H})...")
        mlp_result = train_mlp_for_horizon(train_h, val_h, test_h, H)
        print(f"  MLP H={H}: F1={mlp_result['f1']:.3f}  AUC={mlp_result['auc']:.3f}  "
              f"P={mlp_result['precision']:.3f}  R={mlp_result['recall']:.3f}")
        
        results[f'H={H}'] = {
            'horizon': H,
            'mlp': mlp_result,
        }
    
    # Summary
    print(f"\n{'='*70}")
    print(f"  SUMMARY: Horizon Variation")
    print(f"{'='*70}")
    print(f"\n{'Horizon':<10s} {'MLP F1':>8s} {'MLP AUC':>8s} {'MLP Prec':>9s} {'MLP Rec':>8s}")
    print("-" * 50)
    for H in horizons:
        r = results[f'H={H}']
        m = r['mlp']
        print(f"H={H:<7d} {m['f1']:>8.3f} {m['auc']:>8.3f} {m['precision']:>9.3f} {m['recall']:>8.3f}")
    
    print(f"\nGCN H=6 reference: F1=0.605, AUC=0.720")
    
    # Save
    os.makedirs('logs', exist_ok=True)
    with open(os.path.join('logs', 'exp5_horizon_results.json'), 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f"Results saved to logs/exp5_horizon_results.json")
    
    return results


if __name__ == '__main__':
    main()
