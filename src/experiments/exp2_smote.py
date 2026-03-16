"""
Experiment 2: SMOTE for Class Imbalance

Replace simple oversampling (duplicating collision graphs) with SMOTE-based
synthetic minority generation.

Approach: Flatten graph features to 352-dim vectors, apply SMOTE, reconstruct
graphs. Train GCN on SMOTE-augmented data.

Run with: python src/experiments/exp2_smote.py
"""

import os
import sys
import json
import time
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
from imblearn.over_sampling import SMOTE

from src.models.gcn_collision import (
    create_collision_gcn, compute_normalized_adjacency, build_adjacency_matrix
)
from src.train_gnn_collision import (
    load_graph_dataset, compute_class_weights, evaluate
)

GRAPH_DIR = os.path.join('data', 'processed', 'collision_graphs')


def smote_augment_graphs(graphs, random_state=42):
    """
    Apply SMOTE to graph dataset.
    
    Strategy: Flatten each graph's node features (32×11=352) into a vector,
    apply SMOTE to generate synthetic minority samples, then reconstruct 
    graphs with the same adjacency structure.
    """
    # Flatten features
    X_flat = np.array([g['node_features'].numpy().flatten() for g in graphs])
    y = np.array([int(g['graph_label'].item()) for g in graphs])
    
    n_pos = y.sum()
    n_neg = len(y) - n_pos
    print(f"  Before SMOTE: {len(y)} graphs ({n_pos} pos, {n_neg} neg, {n_pos/len(y)*100:.1f}%)")
    
    # Apply SMOTE
    smote = SMOTE(random_state=random_state, k_neighbors=min(5, n_pos - 1))
    X_resampled, y_resampled = smote.fit_resample(X_flat, y)
    
    n_pos_new = y_resampled.sum()
    n_neg_new = len(y_resampled) - n_pos_new
    n_synthetic = len(y_resampled) - len(y)
    print(f"  After SMOTE:  {len(y_resampled)} graphs ({n_pos_new} pos, {n_neg_new} neg)")
    print(f"  Synthetic samples generated: {n_synthetic}")
    
    # Reconstruct graphs
    # Original graphs keep their structure; synthetic ones get the same adjacency
    # Use first graph as template for adjacency
    template_A = graphs[0]['adjacency']
    template_A_hat = graphs[0]['A_hat']
    
    new_graphs = []
    for i in range(len(y_resampled)):
        if i < len(graphs):
            # Original graph — keep as-is
            new_graphs.append(graphs[i])
        else:
            # Synthetic graph — reconstruct from flattened features
            feats = X_resampled[i].reshape(32, 11)
            label = float(y_resampled[i])
            
            new_graph = {
                'node_features': torch.tensor(feats, dtype=torch.float32),
                'adjacency': template_A,
                'A_hat': template_A_hat,
                'node_labels': torch.zeros(32, dtype=torch.long),  # Approximate labels
                'graph_label': torch.tensor(label, dtype=torch.float32),
                'k_obs': 10,
                'H_pred': 6,
            }
            
            # Assign node labels based on the distance feature (feature 8)
            # For synthetic graphs, use feature-based labeling
            dist_feats = feats[:16, 8]  # first 16 nodes (vessel 1)
            for j in range(16):
                d = dist_feats[j]
                if d < 0.15:  # close → collision
                    new_graph['node_labels'][j] = 2
                    new_graph['node_labels'][16 + j] = 2
                elif d < 0.4:  # medium → warning
                    new_graph['node_labels'][j] = 1
                    new_graph['node_labels'][16 + j] = 1
                else:
                    new_graph['node_labels'][j] = 0
                    new_graph['node_labels'][16 + j] = 0
            
            new_graphs.append(new_graph)
    
    # Shuffle
    np.random.seed(random_state)
    indices = np.random.permutation(len(new_graphs))
    new_graphs = [new_graphs[i] for i in indices]
    
    return new_graphs


def train_gcn_with_smote(
    train_graphs, val_graphs, test_graphs,
    max_epochs=40, patience=15,
):
    """Train GCN with SMOTE-augmented training data."""
    
    print("\n" + "="*70)
    print("  EXPERIMENT 2: GCN with SMOTE Augmentation")
    print("="*70)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")
    
    # SMOTE augmentation
    print("\nApplying SMOTE to training data...")
    smote_train = smote_augment_graphs(train_graphs)
    
    # Model — same as GCN v1
    model = create_collision_gcn(
        node_feat_dim=11, hidden_dim=64, num_gcn_layers=3, dropout=0.3
    ).to(device)
    
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {n_params:,}")
    
    # Loss — recompute class weights for SMOTE data
    class_weights = compute_class_weights(smote_train, device=device)
    node_criterion = nn.CrossEntropyLoss(weight=class_weights)
    
    # With SMOTE, classes are balanced, so use pos_weight=1.0
    graph_criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([1.5], device=device)  # Mild weighting since SMOTE balanced
    )
    
    optimizer = Adam(model.parameters(), lr=5e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=7)
    
    best_val_f1 = 0
    best_epoch = 0
    epochs_no_improve = 0
    best_state = None
    
    node_loss_weight = 0.4
    graph_loss_weight = 0.6
    
    for epoch in range(1, max_epochs + 1):
        t0 = time.time()
        
        # Train — NO additional oversampling since SMOTE already balanced
        model.train()
        total_loss = 0.0
        n_graphs = len(smote_train)
        indices = np.random.permutation(n_graphs)
        
        for idx in indices:
            g = smote_train[idx]
            X = g['node_features'].to(device)
            A_hat = g['A_hat'].to(device)
            node_labels = g['node_labels'].to(device)
            graph_label = g['graph_label'].to(device)
            
            optimizer.zero_grad()
            node_logits, graph_logit = model(X, A_hat)
            
            n_loss = node_criterion(node_logits, node_labels)
            g_loss = graph_criterion(graph_logit.view(1), graph_label.view(1))
            loss = node_loss_weight * n_loss + graph_loss_weight * g_loss
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item()
        
        # Validate
        val_metrics, _ = evaluate(
            model, val_graphs, node_criterion, graph_criterion,
            device, node_loss_weight=node_loss_weight, graph_loss_weight=graph_loss_weight
        )
        
        val_f1 = val_metrics['graph_f1']
        scheduler.step(val_f1)
        elapsed = time.time() - t0
        
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch
            epochs_no_improve = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            epochs_no_improve += 1
        
        if epoch % 5 == 0 or epoch == 1:
            print(f"  Epoch {epoch:3d}: loss={total_loss/n_graphs:.4f}  "
                  f"val_F1={val_f1:.3f}  val_AUC={val_metrics.get('graph_auc', 0):.3f}  "
                  f"best={best_val_f1:.3f}@{best_epoch}  ({elapsed:.1f}s)")
        
        if epochs_no_improve >= patience:
            print(f"  Early stopping at epoch {epoch} (patience={patience})")
            break
    
    print(f"\n  Best val F1: {best_val_f1:.3f} at epoch {best_epoch}")
    
    # Test
    if best_state:
        model.load_state_dict(best_state)
    model.to(device)
    
    test_metrics, test_details = evaluate(
        model, test_graphs, node_criterion, graph_criterion,
        device, node_loss_weight=node_loss_weight, graph_loss_weight=graph_loss_weight
    )
    
    print(f"\n{'─'*50}")
    print(f"  TEST RESULTS: SMOTE GCN")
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
    
    results = {
        'experiment': 'Exp 2: SMOTE Augmentation',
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
    }
    
    # Summary
    print(f"\n{'='*70}")
    print(f"  COMPARISON")
    print(f"{'='*70}")
    print(f"{'Model':<25s} {'F1':>6s} {'AUC':>6s} {'Prec':>6s} {'Rec':>6s}")
    print("-" * 55)
    print(f"{'GCN v1 (oversampling)':<25s} {'0.605':>6s} {'0.720':>6s} {'0.493':>6s} {'0.782':>6s}")
    print(f"{'GCN + SMOTE':<25s} {test_metrics['graph_f1']:>6.3f} {test_metrics.get('graph_auc', 0):>6.3f} "
          f"{test_metrics['graph_precision']:>6.3f} {test_metrics['graph_recall']:>6.3f}")
    print(f"{'MLP baseline':<25s} {'0.904':>6s} {'0.988':>6s} {'0.852':>6s} {'0.962':>6s}")
    
    # Save
    os.makedirs('logs', exist_ok=True)
    with open(os.path.join('logs', 'exp2_smote_results.json'), 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to logs/exp2_smote_results.json")
    
    return results


def main():
    train_graphs, val_graphs, test_graphs = load_graph_dataset(GRAPH_DIR)
    results = train_gcn_with_smote(train_graphs, val_graphs, test_graphs)
    return results


if __name__ == '__main__':
    main()
