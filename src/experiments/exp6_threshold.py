"""
Experiment 6: Threshold Investigation

Test how the graph-label distance threshold affects classification.
Current: graph is "collision" if any future distance < 5000m.
Test at 2000m, 3000m, 5000m (current), 7000m.

Run with: python src/experiments/exp6_threshold.py
"""

import os
import sys
import json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.metrics import (
    f1_score, roc_auc_score, precision_score, recall_score
)

from src.train_gnn_collision import load_graph_dataset
from src.experiments.exp1_baselines import CollisionMLP, oversample_arrays

GRAPH_DIR = os.path.join('data', 'processed', 'collision_graphs')


def relabel_graphs(graphs, threshold_m):
    """
    Relabel graphs using a different collision threshold.
    Uses the stored 'distances' array to recompute labels.
    """
    relabeled = []
    k_obs = 10
    
    for g in graphs:
        if 'distances' not in g:
            continue
        
        distances = g['distances']
        future_dists = distances[k_obs:]
        new_label = 1.0 if np.any(future_dists < threshold_m) else 0.0
        
        new_g = dict(g)  # shallow copy
        new_g['graph_label'] = torch.tensor(new_label, dtype=torch.float32)
        relabeled.append(new_g)
    
    n_pos = sum(1 for g in relabeled if g['graph_label'].item() == 1)
    pct = n_pos / len(relabeled) * 100 if relabeled else 0
    print(f"  Threshold {threshold_m}m: {len(relabeled)} graphs, "
          f"{n_pos} pos ({pct:.1f}%)")
    
    return relabeled


def extract_flat(graphs):
    """Flatten graph features and labels."""
    X = np.array([g['node_features'].numpy().flatten() for g in graphs])
    y = np.array([int(g['graph_label'].item()) for g in graphs])
    return X.astype(np.float32), y.astype(np.int64)


def train_mlp(X_train, y_train, X_val, y_val, X_test, y_test,
              max_epochs=60, patience=20, batch_size=64):
    """Train MLP and return test metrics."""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    if y_train.sum() < 5 or (len(y_train) - y_train.sum()) < 5:
        return {'f1': 0, 'auc': 0, 'precision': 0, 'recall': 0,
                'note': 'Too few samples in one class'}
    
    X_train_os, y_train_os = oversample_arrays(X_train, y_train, target_ratio=0.4)
    
    n_pos = y_train.sum()
    n_neg = len(y_train) - n_pos
    pos_weight = min(float(n_neg) / max(float(n_pos), 1), 3.0)
    
    model = CollisionMLP(input_dim=X_train.shape[1], hidden_dims=[128, 64], dropout=0.3).to(device)
    optimizer = Adam(model.parameters(), lr=5e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=7)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], device=device))
    
    X_t = torch.tensor(X_train_os, device=device)
    y_t = torch.tensor(y_train_os, dtype=torch.float32, device=device)
    X_v = torch.tensor(X_val, device=device)
    X_te = torch.tensor(X_test, device=device)
    
    best_f1 = 0
    best_epoch = 0
    no_improve = 0
    best_state = None
    
    for epoch in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(len(X_t), device=device)
        for s in range(0, len(X_t), batch_size):
            idx = perm[s:s + batch_size]
            logits = model(X_t[idx])
            loss = criterion(logits, y_t[idx])
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        
        model.eval()
        with torch.no_grad():
            vp = torch.sigmoid(model(X_v)).cpu().numpy()
            vf = f1_score(y_val, (vp >= 0.5).astype(int), zero_division=0)
        
        scheduler.step(vf)
        if vf > best_f1:
            best_f1 = vf
            best_epoch = epoch
            no_improve = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            no_improve += 1
        if no_improve >= patience:
            break
    
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        tp = torch.sigmoid(model(X_te)).cpu().numpy()
        pred = (tp >= 0.5).astype(int)
    
    result = {
        'f1': float(f1_score(y_test, pred, zero_division=0)),
        'precision': float(precision_score(y_test, pred, zero_division=0)),
        'recall': float(recall_score(y_test, pred, zero_division=0)),
        'best_epoch': best_epoch,
    }
    if len(np.unique(y_test)) > 1:
        result['auc'] = float(roc_auc_score(y_test, tp))
    else:
        result['auc'] = float('nan')
    
    return result


def main():
    print("="*70)
    print("  EXPERIMENT 6: Threshold Investigation")
    print("="*70)
    
    train_graphs, val_graphs, test_graphs = load_graph_dataset(GRAPH_DIR)
    
    thresholds = [2000, 3000, 5000, 7000]
    results = {}
    
    for thresh in thresholds:
        print(f"\n{'─'*60}")
        print(f"  Threshold: {thresh}m")
        print(f"{'─'*60}")
        
        train_r = relabel_graphs(train_graphs, thresh)
        val_r = relabel_graphs(val_graphs, thresh)
        test_r = relabel_graphs(test_graphs, thresh)
        
        X_train, y_train = extract_flat(train_r)
        X_val, y_val = extract_flat(val_r)
        X_test, y_test = extract_flat(test_r)
        
        print(f"  Train: {y_train.sum()} pos / {len(y_train)-y_train.sum()} neg")
        print(f"  Test:  {y_test.sum()} pos / {len(y_test)-y_test.sum()} neg")
        
        print(f"  Training MLP...")
        mlp_result = train_mlp(X_train, y_train, X_val, y_val, X_test, y_test)
        
        results[f'{thresh}m'] = {
            'threshold_m': thresh,
            'train_pos_pct': float(y_train.sum() / len(y_train) * 100),
            'test_pos_pct': float(y_test.sum() / len(y_test) * 100),
            'mlp': mlp_result,
        }
        
        print(f"  MLP: F1={mlp_result['f1']:.3f}  AUC={mlp_result.get('auc',0):.3f}  "
              f"P={mlp_result['precision']:.3f}  R={mlp_result['recall']:.3f}")
    
    # Summary
    print(f"\n{'='*70}")
    print(f"  SUMMARY: Threshold Investigation (MLP)")
    print(f"{'='*70}")
    print(f"\n{'Threshold':<12s} {'%Pos':>6s} {'F1':>6s} {'AUC':>6s} {'Prec':>6s} {'Rec':>6s}")
    print("-" * 48)
    for thresh in thresholds:
        r = results[f'{thresh}m']
        m = r['mlp']
        marker = " ←current" if thresh == 5000 else ""
        print(f"{thresh:<12d} {r['test_pos_pct']:>5.1f}% {m['f1']:>6.3f} {m.get('auc',0):>6.3f} "
              f"{m['precision']:>6.3f} {m['recall']:>6.3f}{marker}")
    
    print(f"\nGCN at 5000m: F1=0.605, AUC=0.720")
    
    os.makedirs('logs', exist_ok=True)
    with open(os.path.join('logs', 'exp6_threshold_results.json'), 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f"Results saved to logs/exp6_threshold_results.json")
    
    return results


if __name__ == '__main__':
    main()
