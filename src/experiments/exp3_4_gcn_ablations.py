"""
Experiments 3 & 4: GCN Hyperparameter Ablations

Exp 3: Remove dropout (dropout=0.0 vs current 0.3)
Exp 4: AdaGrad optimizer (vs current Adam)

Each experiment changes exactly ONE thing from the GCN v1 baseline.

Run with: python src/experiments/exp3_4_gcn_ablations.py
"""

import os
import sys
import json
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
import torch.nn as nn
from torch.optim import Adam, Adagrad
from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix
)

from src.models.gcn_collision import (
    create_collision_gcn, compute_normalized_adjacency, build_adjacency_matrix
)
from src.train_gnn_collision import (
    load_graph_dataset, compute_class_weights, oversample_positives,
    train_epoch, evaluate
)

GRAPH_DIR = os.path.join('data', 'processed', 'collision_graphs')


def train_gcn_variant(
    train_graphs, val_graphs, test_graphs,
    experiment_name: str,
    dropout: float = 0.3,
    optimizer_type: str = 'adam',
    lr: float = 5e-4,
    hidden_dim: int = 64,
    num_gcn_layers: int = 3,
    node_feat_dim: int = 11,
    max_epochs: int = 40,
    patience: int = 15,
    node_loss_weight: float = 0.4,
    graph_loss_weight: float = 0.6,
):
    """Train a GCN variant and return test metrics."""
    
    print(f"\n{'='*70}")
    print(f"  {experiment_name}")
    print(f"  dropout={dropout}, optimizer={optimizer_type}, lr={lr}")
    print(f"{'='*70}")
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")
    
    # Model
    model = create_collision_gcn(
        node_feat_dim=node_feat_dim,
        hidden_dim=hidden_dim,
        num_gcn_layers=num_gcn_layers,
        dropout=dropout,
    ).to(device)
    
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {n_params:,}")
    
    # Loss
    class_weights = compute_class_weights(train_graphs, device=device)
    node_criterion = nn.CrossEntropyLoss(weight=class_weights)
    
    n_pos = sum(1 for g in train_graphs if g['graph_label'].item() == 1)
    n_neg = len(train_graphs) - n_pos
    pos_weight = min(float(n_neg) / max(float(n_pos), 1), 3.0)
    graph_criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pos_weight], device=device)
    )
    print(f"pos_weight: {pos_weight:.2f}")
    
    # Optimizer
    if optimizer_type == 'adam':
        optimizer = Adam(model.parameters(), lr=lr)
    elif optimizer_type == 'adagrad':
        optimizer = Adagrad(model.parameters(), lr=lr)
    else:
        raise ValueError(f"Unknown optimizer: {optimizer_type}")
    
    scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=7)
    
    # Training loop
    best_val_f1 = 0
    best_epoch = 0
    epochs_no_improve = 0
    best_state = None
    history = []
    
    for epoch in range(1, max_epochs + 1):
        t0 = time.time()
        
        train_metrics = train_epoch(
            model, train_graphs, optimizer, node_criterion, graph_criterion,
            device, node_loss_weight=node_loss_weight, graph_loss_weight=graph_loss_weight
        )
        
        val_metrics, _ = evaluate(
            model, val_graphs, node_criterion, graph_criterion,
            device, node_loss_weight=node_loss_weight, graph_loss_weight=graph_loss_weight
        )
        
        val_f1 = val_metrics['graph_f1']
        scheduler.step(val_f1)
        
        elapsed = time.time() - t0
        history.append({
            'epoch': epoch,
            'train_loss': train_metrics['loss'],
            'val_f1': val_f1,
            'val_auc': val_metrics.get('graph_auc', float('nan')),
            'elapsed': elapsed,
        })
        
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch
            epochs_no_improve = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            epochs_no_improve += 1
        
        if epoch % 5 == 0 or epoch == 1:
            print(f"  Epoch {epoch:3d}: train_loss={train_metrics['loss']:.4f}  "
                  f"val_F1={val_f1:.3f}  val_AUC={val_metrics.get('graph_auc', 0):.3f}  "
                  f"best={best_val_f1:.3f}@{best_epoch}  ({elapsed:.1f}s)")
        
        if epochs_no_improve >= patience:
            print(f"  Early stopping at epoch {epoch} (patience={patience})")
            break
    
    print(f"\n  Best val F1: {best_val_f1:.3f} at epoch {best_epoch}")
    
    # Test evaluation
    if best_state is not None:
        model.load_state_dict(best_state)
    model.to(device)
    
    test_metrics, test_details = evaluate(
        model, test_graphs, node_criterion, graph_criterion,
        device, node_loss_weight=node_loss_weight, graph_loss_weight=graph_loss_weight
    )
    
    # Print results
    print(f"\n{'─'*50}")
    print(f"  TEST RESULTS: {experiment_name}")
    print(f"{'─'*50}")
    print(f"  F1:        {test_metrics['graph_f1']:.4f}")
    print(f"  AUC:       {test_metrics.get('graph_auc', float('nan')):.4f}")
    print(f"  Precision: {test_metrics['graph_precision']:.4f}")
    print(f"  Recall:    {test_metrics['graph_recall']:.4f}")
    print(f"  Accuracy:  {test_metrics['graph_accuracy']:.4f}")
    
    cm = confusion_matrix(test_details['graph_labels'], test_details['graph_preds'])
    print(f"\n  Confusion Matrix:")
    print(f"              Predicted")
    print(f"              Safe   Collision")
    if cm.shape == (2, 2):
        print(f"  Actual Safe      {cm[0,0]:5d}   {cm[0,1]:5d}")
        print(f"         Collision  {cm[1,0]:5d}   {cm[1,1]:5d}")
    print()
    
    return {
        'experiment': experiment_name,
        'config': {
            'dropout': dropout,
            'optimizer': optimizer_type,
            'lr': lr,
            'hidden_dim': hidden_dim,
            'num_gcn_layers': num_gcn_layers,
            'n_params': n_params,
        },
        'best_epoch': best_epoch,
        'best_val_f1': float(best_val_f1),
        'test_metrics': {
            'f1': float(test_metrics['graph_f1']),
            'auc': float(test_metrics.get('graph_auc', float('nan'))),
            'precision': float(test_metrics['graph_precision']),
            'recall': float(test_metrics['graph_recall']),
            'accuracy': float(test_metrics['graph_accuracy']),
        },
        'confusion_matrix': cm.tolist(),
        'history': history,
    }


def main():
    print("="*70)
    print("  EXPERIMENTS 3 & 4: GCN Hyperparameter Ablations")
    print("="*70)
    
    train_graphs, val_graphs, test_graphs = load_graph_dataset(GRAPH_DIR)
    
    all_results = []
    
    # ── Experiment 3: No Dropout ──
    result_no_dropout = train_gcn_variant(
        train_graphs, val_graphs, test_graphs,
        experiment_name="Exp 3: No Dropout (dropout=0.0)",
        dropout=0.0,
        optimizer_type='adam',
        lr=5e-4,
    )
    all_results.append(result_no_dropout)
    
    # ── Experiment 4: AdaGrad Optimizer ──
    result_adagrad = train_gcn_variant(
        train_graphs, val_graphs, test_graphs,
        experiment_name="Exp 4: AdaGrad (lr=0.01, dropout=0.3)",
        dropout=0.3,
        optimizer_type='adagrad',
        lr=0.01,  # AdaGrad typically needs higher initial LR
    )
    all_results.append(result_adagrad)
    
    # ── Experiment 3+4 Combined: No Dropout + AdaGrad ──
    result_combined = train_gcn_variant(
        train_graphs, val_graphs, test_graphs,
        experiment_name="Exp 3+4: No Dropout + AdaGrad",
        dropout=0.0,
        optimizer_type='adagrad',
        lr=0.01,
    )
    all_results.append(result_combined)
    
    # ── Summary ──
    print("\n" + "="*70)
    print("  SUMMARY: GCN Ablation Results")
    print("="*70)
    print(f"\n{'Experiment':<35s} {'F1':>6s} {'AUC':>6s} {'Prec':>6s} {'Rec':>6s} {'Epoch':>6s}")
    print("-" * 70)
    
    # Add original GCN reference
    print(f"{'GCN v1 (baseline)':<35s} {'0.605':>6s} {'0.720':>6s} {'0.493':>6s} {'0.782':>6s} {'10':>6s}")
    
    for r in all_results:
        m = r['test_metrics']
        print(f"{r['experiment']:<35s} {m['f1']:>6.3f} {m['auc']:>6.3f} "
              f"{m['precision']:>6.3f} {m['recall']:>6.3f} {r['best_epoch']:>6d}")
    
    print(f"\n{'MLP baseline (reference)':<35s} {'0.904':>6s} {'0.988':>6s} {'0.852':>6s} {'0.962':>6s} {'58':>6s}")
    
    # Save
    os.makedirs('logs', exist_ok=True)
    output_path = os.path.join('logs', 'exp3_4_ablation_results.json')
    with open(output_path, 'w') as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\nResults saved to {output_path}")
    
    return all_results


if __name__ == '__main__':
    main()
