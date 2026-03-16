"""
Experiment 1: Baseline comparisons for GCN collision prediction.

1A: Distance heuristic — predict collision if min predicted distance < threshold
1B: MLP baseline — flatten graph features → MLP → binary output

Both use the same test set and evaluation as the GCN.

Run with: python src/experiments/exp1_baselines.py
"""

import os
import sys
import json
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix
)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

GRAPH_DIR = os.path.join('data', 'processed', 'collision_graphs')


# ═══════════════════════════════════════════════════════════════════════
# Data loading
# ═══════════════════════════════════════════════════════════════════════

def load_graphs(split='test'):
    path = os.path.join(GRAPH_DIR, f'{split}_graphs.pt')
    graphs = torch.load(path, weights_only=False)
    print(f"Loaded {len(graphs)} {split} graphs")
    return graphs


def extract_flat_features(graphs):
    """Flatten graph node features → (N_samples, 32*11) for MLP."""
    X_list = []
    y_list = []
    for g in graphs:
        feats = g['node_features']  # (32, 11)
        X_list.append(feats.flatten().numpy())
        y_list.append(int(g['graph_label'].item()))
    return np.array(X_list, dtype=np.float32), np.array(y_list, dtype=np.int64)


# ═══════════════════════════════════════════════════════════════════════
# Experiment 1A: Distance Heuristic Baseline
# ═══════════════════════════════════════════════════════════════════════

def run_heuristic_baseline(graphs, threshold_sweep=True):
    """
    Predict collision if min future inter-vessel distance < threshold.
    
    Each graph stores 'future_distances' (H values, in meters) computed from
    ground-truth positions. But to be fair, the heuristic should use the same
    information available to the GCN — the node features (which use LSTM predictions).
    
    We use two variants:
    - GT distances: from graph['future_distances'] — upper bound (uses ground truth)
    - Feature distances: from node features dist_norm — what the model actually sees
    """
    print("\n" + "="*70)
    print("EXPERIMENT 1A: Distance Heuristic Baseline")
    print("="*70)
    
    labels = np.array([int(g['graph_label'].item()) for g in graphs])
    
    # ── Variant 1: Using stored future distances (ground truth) ──
    if 'future_distances' in graphs[0]:
        gt_min_dists = np.array([g['future_distances'].min() for g in graphs])
        
        if threshold_sweep:
            print("\n--- GT Distance Threshold Sweep ---")
            best_f1 = 0
            best_thresh = 0
            for thresh in range(1000, 10001, 500):
                preds = (gt_min_dists < thresh).astype(int)
                f1 = f1_score(labels, preds, zero_division=0)
                if f1 > best_f1:
                    best_f1 = f1
                    best_thresh = thresh
                print(f"  Threshold {thresh:6d}m: F1={f1:.3f}  "
                      f"P={precision_score(labels, preds, zero_division=0):.3f}  "
                      f"R={recall_score(labels, preds, zero_division=0):.3f}")
            
            print(f"\n  Best GT threshold: {best_thresh}m → F1={best_f1:.3f}")
            
            # Get full metrics at best threshold
            preds_best = (gt_min_dists < best_thresh).astype(int)
            gt_metrics = compute_all_metrics(labels, preds_best, 
                                              1.0 - gt_min_dists / gt_min_dists.max())
            gt_metrics['threshold_m'] = best_thresh
            print_metrics("1A-GT (ground truth distances)", gt_metrics)
    else:
        gt_metrics = None
        print("  No ground truth distances stored in graphs")
    
    # ── Variant 2: Using node feature distances (what model sees) ──
    # Feature index 8 is dist_norm_scaled (inter-vessel distance, normalized)
    # Only look at virtual nodes (future predictions)
    feat_min_dists = []
    for g in graphs:
        feats = g['node_features'].numpy()
        k_obs = g.get('k_obs', 10)
        N = feats.shape[0] // 2  # nodes per vessel
        
        # Virtual node indices for vessel 1: k_obs to N-1
        # dist_norm_scaled is feature index 8
        v1_virtual_dists = feats[k_obs:N, 8]  # vessel 1 virtual nodes
        v2_virtual_dists = feats[N + k_obs:, 8]  # vessel 2 virtual nodes
        
        # Both should be the same (same inter-vessel distance)
        min_dist = min(v1_virtual_dists.min(), v2_virtual_dists.min())
        feat_min_dists.append(min_dist)
    
    feat_min_dists = np.array(feat_min_dists)
    
    print("\n--- Feature-Based Distance Threshold Sweep ---")
    best_f1 = 0
    best_thresh = 0
    for thresh in np.arange(0.05, 1.01, 0.05):
        preds = (feat_min_dists < thresh).astype(int)
        f1 = f1_score(labels, preds, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_thresh = thresh
        prec = precision_score(labels, preds, zero_division=0)
        rec = recall_score(labels, preds, zero_division=0)
        print(f"  Threshold {thresh:.2f}: F1={f1:.3f}  P={prec:.3f}  R={rec:.3f}")
    
    print(f"\n  Best feature threshold: {best_thresh:.2f} → F1={best_f1:.3f}")
    
    preds_feat = (feat_min_dists < best_thresh).astype(int)
    # Use 1-dist as "probability" for AUC
    feat_probs = 1.0 - feat_min_dists
    feat_metrics = compute_all_metrics(labels, preds_feat, feat_probs)
    feat_metrics['threshold_norm'] = float(best_thresh)
    print_metrics("1A-Feat (feature distances)", feat_metrics)
    
    return {'gt': gt_metrics, 'feature': feat_metrics}


# ═══════════════════════════════════════════════════════════════════════
# Experiment 1B: MLP Baseline
# ═══════════════════════════════════════════════════════════════════════

class CollisionMLP(nn.Module):
    """Simple MLP baseline: flatten all graph features → binary prediction."""
    
    def __init__(self, input_dim=352, hidden_dims=[128, 64], dropout=0.3):
        super().__init__()
        layers = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.BatchNorm1d(h_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            ])
            prev_dim = h_dim
        layers.append(nn.Linear(prev_dim, 1))
        self.net = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.net(x).squeeze(-1)


def oversample_arrays(X, y, target_ratio=0.4):
    """Oversample positive class in flat arrays."""
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    
    target_pos = int(len(neg_idx) * target_ratio / (1.0 - target_ratio))
    if target_pos <= len(pos_idx):
        return X, y
    
    extra_idx = np.random.choice(pos_idx, size=target_pos - len(pos_idx), replace=True)
    all_idx = np.concatenate([np.arange(len(y)), extra_idx])
    np.random.shuffle(all_idx)
    return X[all_idx], y[all_idx]


def run_mlp_baseline(train_graphs, val_graphs, test_graphs,
                     hidden_dims=[128, 64], dropout=0.3, lr=5e-4,
                     max_epochs=100, patience=20, batch_size=64):
    """Train and evaluate MLP baseline."""
    print("\n" + "="*70)
    print("EXPERIMENT 1B: MLP Baseline")
    print("="*70)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")
    
    # Extract flat features
    X_train, y_train = extract_flat_features(train_graphs)
    X_val, y_val = extract_flat_features(val_graphs)
    X_test, y_test = extract_flat_features(test_graphs)
    
    print(f"Feature dim: {X_train.shape[1]}")
    print(f"Train: {len(X_train)} ({y_train.sum()} pos, {len(y_train)-y_train.sum()} neg)")
    print(f"Val:   {len(X_val)} ({y_val.sum()} pos)")
    print(f"Test:  {len(X_test)} ({y_test.sum()} pos)")
    
    # Oversample training
    X_train_os, y_train_os = oversample_arrays(X_train, y_train, target_ratio=0.4)
    print(f"After oversampling: {len(X_train_os)} ({y_train_os.sum()} pos)")
    
    # Compute pos_weight (same as GCN)
    n_pos = y_train.sum()
    n_neg = len(y_train) - n_pos
    pos_weight = min(float(n_neg) / max(float(n_pos), 1), 3.0)
    print(f"pos_weight: {pos_weight:.2f}")
    
    # Model
    input_dim = X_train.shape[1]
    model = CollisionMLP(input_dim=input_dim, hidden_dims=hidden_dims, dropout=dropout).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"MLP parameters: {n_params:,}")
    
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=7
    )
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pos_weight], device=device)
    )
    
    # Convert to tensors
    X_train_t = torch.tensor(X_train_os, device=device)
    y_train_t = torch.tensor(y_train_os, dtype=torch.float32, device=device)
    X_val_t = torch.tensor(X_val, device=device)
    y_val_t = torch.tensor(y_val, dtype=torch.float32, device=device)
    X_test_t = torch.tensor(X_test, device=device)
    
    best_val_f1 = 0
    best_epoch = 0
    epochs_no_improve = 0
    best_state = None
    
    for epoch in range(1, max_epochs + 1):
        # ── Train ──
        model.train()
        # Shuffle training batches
        perm = torch.randperm(len(X_train_t), device=device)
        epoch_loss = 0.0
        n_batches = 0
        
        for start in range(0, len(X_train_t), batch_size):
            idx = perm[start:start + batch_size]
            logits = model(X_train_t[idx])
            loss = criterion(logits, y_train_t[idx])
            
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            epoch_loss += loss.item()
            n_batches += 1
        
        # ── Validate ──
        model.eval()
        with torch.no_grad():
            val_logits = model(X_val_t)
            val_probs = torch.sigmoid(val_logits).cpu().numpy()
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
        
        if epoch % 10 == 0 or epoch == 1:
            print(f"  Epoch {epoch:3d}: loss={epoch_loss/n_batches:.4f}  "
                  f"val_F1={val_f1:.3f}  best={best_val_f1:.3f}@{best_epoch}")
        
        if epochs_no_improve >= patience:
            print(f"  Early stopping at epoch {epoch} (patience={patience})")
            break
    
    print(f"\n  Best val F1: {best_val_f1:.3f} at epoch {best_epoch}")
    
    # ── Test ──
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        test_logits = model(X_test_t)
        test_probs = torch.sigmoid(test_logits).cpu().numpy()
        test_preds = (test_probs >= 0.5).astype(int)
    
    metrics = compute_all_metrics(y_test, test_preds, test_probs)
    metrics['best_epoch'] = best_epoch
    metrics['best_val_f1'] = float(best_val_f1)
    metrics['n_params'] = n_params
    print_metrics("1B: MLP Baseline", metrics)
    
    return metrics, model


# ═══════════════════════════════════════════════════════════════════════
# Shared utilities
# ═══════════════════════════════════════════════════════════════════════

def compute_all_metrics(labels, preds, probs):
    """Compute standard classification metrics."""
    metrics = {
        'accuracy': float(accuracy_score(labels, preds)),
        'precision': float(precision_score(labels, preds, zero_division=0)),
        'recall': float(recall_score(labels, preds, zero_division=0)),
        'f1': float(f1_score(labels, preds, zero_division=0)),
    }
    
    if len(np.unique(labels)) > 1:
        metrics['auc'] = float(roc_auc_score(labels, probs))
        metrics['ap'] = float(average_precision_score(labels, probs))
    else:
        metrics['auc'] = float('nan')
        metrics['ap'] = float('nan')
    
    cm = confusion_matrix(labels, preds)
    metrics['confusion_matrix'] = cm.tolist()
    
    return metrics


def print_metrics(name, metrics):
    """Pretty-print metrics."""
    print(f"\n{'─'*50}")
    print(f"  {name}")
    print(f"{'─'*50}")
    print(f"  F1:        {metrics['f1']:.4f}")
    print(f"  AUC:       {metrics.get('auc', float('nan')):.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall:    {metrics['recall']:.4f}")
    print(f"  Accuracy:  {metrics['accuracy']:.4f}")
    if 'ap' in metrics:
        print(f"  Avg Prec:  {metrics['ap']:.4f}")
    cm = metrics.get('confusion_matrix', [])
    if len(cm) == 2:
        print(f"\n  Confusion Matrix:")
        print(f"              Predicted")
        print(f"              Safe   Collision")
        print(f"  Actual Safe      {cm[0][0]:5d}   {cm[0][1]:5d}")
        print(f"         Collision  {cm[1][0]:5d}   {cm[1][1]:5d}")
    print()


# ═══════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════

def main():
    print("="*70)
    print("  EXPERIMENT 1: Baseline Comparisons")
    print("  (Distance Heuristic + MLP vs GCN)")
    print("="*70)
    
    # Load all splits
    train_graphs = load_graphs('train')
    val_graphs = load_graphs('val')
    test_graphs = load_graphs('test')
    
    results = {}
    
    # ── 1A: Distance Heuristic ──
    heuristic_results = run_heuristic_baseline(test_graphs)
    results['heuristic_gt'] = heuristic_results.get('gt', {})
    results['heuristic_feat'] = heuristic_results.get('feature', {})
    
    # ── 1B: MLP Baseline ──
    mlp_metrics, mlp_model = run_mlp_baseline(train_graphs, val_graphs, test_graphs)
    results['mlp'] = mlp_metrics
    
    # ── GCN reference (from saved results) ──
    gcn_results_path = os.path.join('logs', 'gcn_collision_results.json')
    if os.path.exists(gcn_results_path):
        with open(gcn_results_path) as f:
            gcn_data = json.load(f)
        results['gcn'] = {
            'f1': gcn_data['test_metrics']['graph_f1'],
            'auc': gcn_data['test_metrics']['graph_auc'],
            'precision': gcn_data['test_metrics']['graph_precision'],
            'recall': gcn_data['test_metrics']['graph_recall'],
            'accuracy': gcn_data['test_metrics']['graph_accuracy'],
        }
    
    # ── Summary ──
    print("\n" + "="*70)
    print("  SUMMARY: Baseline Comparison")
    print("="*70)
    print(f"\n{'Model':<25s} {'F1':>6s} {'AUC':>6s} {'Prec':>6s} {'Rec':>6s} {'Acc':>6s}")
    print("-" * 60)
    
    for name, key in [
        ('Heuristic (GT dist)', 'heuristic_gt'),
        ('Heuristic (feat dist)', 'heuristic_feat'),
        ('MLP baseline', 'mlp'),
        ('GCN (current)', 'gcn'),
    ]:
        m = results.get(key, {})
        if m:
            print(f"{name:<25s} {m.get('f1',0):>6.3f} {m.get('auc',0):>6.3f} "
                  f"{m.get('precision',0):>6.3f} {m.get('recall',0):>6.3f} "
                  f"{m.get('accuracy',0):>6.3f}")
    
    # Save results
    os.makedirs('logs', exist_ok=True)
    output_path = os.path.join('logs', 'exp1_baseline_results.json')
    # Convert any numpy arrays for JSON serialization
    def convert(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.int64, np.int32)):
            return int(obj)
        if isinstance(obj, (np.float64, np.float32)):
            return float(obj)
        return obj
    
    serializable = json.loads(json.dumps(results, default=convert))
    with open(output_path, 'w') as f:
        json.dump(serializable, f, indent=2)
    print(f"\nResults saved to {output_path}")
    
    return results


if __name__ == '__main__':
    main()
