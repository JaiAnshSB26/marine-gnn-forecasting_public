"""
Train and evaluate GCN for maritime collision prediction.

Full pipeline:
1. Build collision graph dataset (if not already cached)
2. Train CollisionGCN with combined node + graph classification loss
3. Evaluate on test set with per-horizon early-warning analysis
4. Save results and generate report

Supervisor guidance (Prof. Buscaldi):
- GCN (not GAT) for node-level classification
- Per-node: safe / maybe / collision
- Graph-level: binary collision score
- Key research question: at which prediction horizon can we reliably detect?
- Multiple predictions → multiple graphs

Run with: python src/train_gnn_collision.py
"""

import os
import sys
import json
import time
import argparse
import numpy as np
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score,
    precision_recall_curve, average_precision_score
)

from src.models.gcn_collision import (
    create_collision_gcn, compute_normalized_adjacency, build_adjacency_matrix
)


# ═══════════════════════════════════════════════════════════════════════
# Data loading
# ═══════════════════════════════════════════════════════════════════════

def load_graph_dataset(data_dir: str):
    """Load pre-built graph datasets."""
    train = torch.load(os.path.join(data_dir, 'train_graphs.pt'), weights_only=False)
    val = torch.load(os.path.join(data_dir, 'val_graphs.pt'), weights_only=False)
    test = torch.load(os.path.join(data_dir, 'test_graphs.pt'), weights_only=False)
    
    print(f"Loaded: train={len(train)}, val={len(val)}, test={len(test)} graphs")
    
    # Count class distribution
    for name, data in [('Train', train), ('Val', val), ('Test', test)]:
        pos = sum(1 for g in data if g['graph_label'].item() == 1)
        neg = len(data) - pos
        print(f"  {name}: {pos} collision, {neg} safe ({pos/(pos+neg)*100:.1f}% positive)")
    
    return train, val, test


def compute_class_weights(train_graphs, num_node_classes=3, device='cpu'):
    """Compute inverse-frequency class weights for imbalanced node labels."""
    all_labels = torch.cat([g['node_labels'] for g in train_graphs])
    counts = torch.bincount(all_labels, minlength=num_node_classes).float()
    
    # Inverse frequency with smoothing
    weights = 1.0 / (counts + 1.0)
    weights = weights / weights.sum() * num_node_classes
    
    print(f"\nNode label distribution (train):")
    label_names = ['safe', 'warning', 'collision']
    for i in range(num_node_classes):
        print(f"  {label_names[i]}: {int(counts[i]):,} ({counts[i]/counts.sum()*100:.1f}%)")
    print(f"  Class weights: {weights.tolist()}")
    
    return weights.to(device)


# ═══════════════════════════════════════════════════════════════════════
# Training
# ═══════════════════════════════════════════════════════════════════════

def oversample_positives(graphs, target_ratio=0.4):
    """Oversample collision (positive) graphs to reduce class imbalance."""
    pos = [g for g in graphs if g['graph_label'].item() == 1]
    neg = [g for g in graphs if g['graph_label'].item() == 0]
    
    if len(pos) == 0:
        return graphs
    
    # How many positives needed for target ratio
    target_pos = int(len(neg) * target_ratio / (1.0 - target_ratio))
    if target_pos <= len(pos):
        return graphs
    
    # Oversample
    rng = np.random.RandomState()
    extra = [pos[i % len(pos)] for i in rng.permutation(target_pos - len(pos))]
    balanced = neg + pos + extra
    rng.shuffle(balanced)
    return balanced


def train_epoch(model, graphs, optimizer, node_criterion, graph_criterion,
                device, node_loss_weight=0.5, graph_loss_weight=0.5):
    """Train for one epoch over all graphs (with oversampled positives)."""
    model.train()
    total_loss = 0.0
    total_node_loss = 0.0
    total_graph_loss = 0.0
    
    # Oversample collision graphs for balanced training
    balanced_graphs = oversample_positives(graphs, target_ratio=0.4)
    n_graphs = len(balanced_graphs)
    
    # Shuffle
    indices = np.random.permutation(n_graphs)
    
    for idx in indices:
        g = balanced_graphs[idx]
        X = g['node_features'].to(device)
        A_hat = g['A_hat'].to(device)
        node_labels = g['node_labels'].to(device)
        graph_label = g['graph_label'].to(device)
        
        optimizer.zero_grad()
        
        node_logits, graph_logit = model(X, A_hat)
        
        # Node classification loss
        n_loss = node_criterion(node_logits, node_labels)
        
        # Graph classification loss (binary cross-entropy)
        g_loss = graph_criterion(graph_logit.view(1), graph_label.view(1))
        
        # Combined loss
        loss = node_loss_weight * n_loss + graph_loss_weight * g_loss
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        total_loss += loss.item()
        total_node_loss += n_loss.item()
        total_graph_loss += g_loss.item()
    
    return {
        'loss': total_loss / n_graphs,
        'node_loss': total_node_loss / n_graphs,
        'graph_loss': total_graph_loss / n_graphs,
    }


@torch.no_grad()
def evaluate(model, graphs, node_criterion, graph_criterion, device,
             node_loss_weight=0.5, graph_loss_weight=0.5):
    """Evaluate model on a set of graphs."""
    model.eval()
    total_loss = 0.0
    
    all_node_preds = []
    all_node_labels = []
    all_graph_preds = []
    all_graph_labels = []
    all_graph_probs = []
    
    for g in graphs:
        X = g['node_features'].to(device)
        A_hat = g['A_hat'].to(device)
        node_labels = g['node_labels'].to(device)
        graph_label = g['graph_label'].to(device)
        
        node_logits, graph_logit = model(X, A_hat)
        
        n_loss = node_criterion(node_logits, node_labels)
        g_loss = graph_criterion(graph_logit.view(1), graph_label.view(1))
        total_loss += (node_loss_weight * n_loss + graph_loss_weight * g_loss).item()
        
        # Predictions
        node_pred = node_logits.argmax(dim=1).cpu()
        graph_prob = torch.sigmoid(graph_logit.squeeze()).cpu().item()
        graph_pred = 1 if graph_prob >= 0.5 else 0
        
        all_node_preds.append(node_pred)
        all_node_labels.append(g['node_labels'])
        all_graph_preds.append(graph_pred)
        all_graph_labels.append(int(g['graph_label'].item()))
        all_graph_probs.append(graph_prob)
    
    # Aggregate
    all_node_preds = torch.cat(all_node_preds).numpy()
    all_node_labels = torch.cat(all_node_labels).numpy()
    all_graph_preds = np.array(all_graph_preds)
    all_graph_labels = np.array(all_graph_labels)
    all_graph_probs = np.array(all_graph_probs)
    
    # Metrics
    metrics = {
        'loss': total_loss / len(graphs),
        # Graph-level metrics
        'graph_accuracy': accuracy_score(all_graph_labels, all_graph_preds),
        'graph_precision': precision_score(all_graph_labels, all_graph_preds, zero_division=0),
        'graph_recall': recall_score(all_graph_labels, all_graph_preds, zero_division=0),
        'graph_f1': f1_score(all_graph_labels, all_graph_preds, zero_division=0),
        # Node-level metrics
        'node_accuracy': accuracy_score(all_node_labels, all_node_preds),
        'node_f1_macro': f1_score(all_node_labels, all_node_preds, average='macro', zero_division=0),
        'node_f1_weighted': f1_score(all_node_labels, all_node_preds, average='weighted', zero_division=0),
    }
    
    # AUC (only if both classes present)
    if len(np.unique(all_graph_labels)) > 1:
        metrics['graph_auc'] = roc_auc_score(all_graph_labels, all_graph_probs)
        metrics['graph_ap'] = average_precision_score(all_graph_labels, all_graph_probs)
    else:
        metrics['graph_auc'] = float('nan')
        metrics['graph_ap'] = float('nan')
    
    return metrics, {
        'node_preds': all_node_preds,
        'node_labels': all_node_labels,
        'graph_preds': all_graph_preds,
        'graph_labels': all_graph_labels,
        'graph_probs': all_graph_probs,
    }


# ═══════════════════════════════════════════════════════════════════════
# Early warning analysis
# ═══════════════════════════════════════════════════════════════════════

@torch.no_grad()
def early_warning_analysis(model, test_graphs, device, horizon=6):
    """
    Evaluate collision detection performance at different prediction horizons.
    
    Key research question (Prof. Buscaldi): At which point (how many predicted
    steps ahead) can we reliably detect collision? Too early = not enough info,
    too late = collision already happening.
    
    For each horizon h = 1, 2, ..., H:
    - Only consider virtual nodes up to step h
    - Mask out later virtual nodes
    - Check if model correctly identifies collision from partial predictions
    """
    model.eval()
    results_per_h = {}
    
    for h in range(1, horizon + 1):
        graph_preds = []
        graph_labels = []
        graph_probs = []
        node_correct_at_h = []
        
        for g in test_graphs:
            k_obs = g['k_obs']
            H_total = g['H_pred']
            N = k_obs + H_total  # nodes per vessel
            
            X = g['node_features'].clone().to(device)
            A_hat = g['A_hat'].clone().to(device)
            
            # Mask virtual nodes beyond step h
            # Vessel 1: indices [k_obs+h, ..., k_obs+H_total-1]
            # Vessel 2: indices [N+k_obs+h, ..., N+k_obs+H_total-1]
            mask_indices = []
            for step in range(h, H_total):
                mask_indices.append(k_obs + step)       # vessel 1
                mask_indices.append(N + k_obs + step)    # vessel 2
            
            if mask_indices:
                for mi in mask_indices:
                    if mi < X.shape[0]:
                        X[mi] = 0.0  # zero out masked nodes
            
            # Create node mask for pooling (only include obs + first h predicted)
            node_mask = torch.ones(2 * N, device=device)
            for mi in mask_indices:
                if mi < node_mask.shape[0]:
                    node_mask[mi] = 0.0
            
            node_logits, graph_logit = model(X, A_hat, node_mask=node_mask)
            
            prob = torch.sigmoid(graph_logit.squeeze()).cpu().item()
            pred = 1 if prob >= 0.5 else 0
            
            graph_preds.append(pred)
            graph_labels.append(int(g['graph_label'].item()))
            graph_probs.append(prob)
            
            # Node accuracy at prediction step h (if it exists)
            if h <= H_total:
                v1_node_idx = k_obs + h - 1  # step h virtual node (0-indexed)
                v2_node_idx = N + k_obs + h - 1
                for ni in [v1_node_idx, v2_node_idx]:
                    if ni < node_logits.shape[0] and ni < g['node_labels'].shape[0]:
                        pred_label = node_logits[ni].argmax().cpu().item()
                        true_label = g['node_labels'][ni].item()
                        node_correct_at_h.append(1 if pred_label == true_label else 0)
        
        graph_preds = np.array(graph_preds)
        graph_labels = np.array(graph_labels)
        graph_probs = np.array(graph_probs)
        
        h_metrics = {
            'horizon': h,
            'graph_accuracy': accuracy_score(graph_labels, graph_preds),
            'graph_precision': precision_score(graph_labels, graph_preds, zero_division=0),
            'graph_recall': recall_score(graph_labels, graph_preds, zero_division=0),
            'graph_f1': f1_score(graph_labels, graph_preds, zero_division=0),
        }
        
        if len(np.unique(graph_labels)) > 1:
            h_metrics['graph_auc'] = roc_auc_score(graph_labels, graph_probs)
        else:
            h_metrics['graph_auc'] = float('nan')
        
        if node_correct_at_h:
            h_metrics['node_accuracy_at_h'] = np.mean(node_correct_at_h)
        else:
            h_metrics['node_accuracy_at_h'] = float('nan')
        
        results_per_h[h] = h_metrics
    
    return results_per_h


# ═══════════════════════════════════════════════════════════════════════
# Results generation
# ═══════════════════════════════════════════════════════════════════════

def generate_results_markdown(
    test_metrics: dict,
    test_details: dict,
    early_warning: dict,
    train_history: dict,
    model_info: dict,
    dataset_info: dict,
    output_path: str
):
    """Generate comprehensive results markdown."""
    
    lines = []
    lines.append("# GCN Collision Prediction — Results Report")
    lines.append("")
    lines.append(f"*Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}*")
    lines.append("")
    
    # ── Research Context ─────────────────────────────────────────────
    lines.append("## 1. Research Context")
    lines.append("")
    lines.append("**Objective**: Predict maritime vessel collisions from partial observed trajectories")
    lines.append("using a two-stage pipeline:")
    lines.append("")
    lines.append("1. **Route Prediction (LSTM Seq2Seq)**: Predict future positions (virtual nodes)")
    lines.append("   from observed partial paths")
    lines.append("2. **Collision Classification (GCN)**: Build a graph from two vessels' observed +")
    lines.append("   predicted paths; classify each node and the overall graph for collision risk")
    lines.append("")
    lines.append("**Supervisor Guidance (Prof. Buscaldi)**:")
    lines.append("- GCN preferred over GAT")
    lines.append("- Per-node classification: safe / warning / collision")
    lines.append("- Graph-level binary collision detection")
    lines.append("- Critical research question: *at which prediction horizon can we reliably detect?*")
    lines.append("")
    
    # ── Architecture ─────────────────────────────────────────────────
    lines.append("## 2. Architecture")
    lines.append("")
    lines.append("### 2.1 Pipeline Overview")
    lines.append("")
    lines.append("```")
    lines.append("Vessel A partial path (k obs) ─┬─→ LSTM Seq2Seq ─→ H virtual nodes (A)")
    lines.append("                               │")
    lines.append("Vessel B partial path (k obs) ─┼─→ LSTM Seq2Seq ─→ H virtual nodes (B)")
    lines.append("                               │")
    lines.append("                               └─→ Build Graph ─→ GCN ─→ Per-node scores")
    lines.append("                                                       └─→ Graph-level collision")
    lines.append("```")
    lines.append("")
    lines.append("### 2.2 Graph Structure")
    lines.append("")
    lines.append(f"- **Observed nodes**: {model_info.get('k_obs', 10)} per vessel (real AIS positions)")
    lines.append(f"- **Virtual nodes**: {model_info.get('H_pred', 6)} per vessel (LSTM predictions)")
    lines.append(f"- **Total nodes per graph**: {model_info.get('total_nodes', 32)}")
    lines.append("- **Edge types**:")
    lines.append("  - Temporal: consecutive time steps within same vessel")
    lines.append("  - Cross-vessel: corresponding time steps between vessels")
    lines.append("  - Self-loops: every node")
    lines.append("")
    lines.append("### 2.3 Node Features (8-dimensional)")
    lines.append("")
    lines.append("| Feature | Description |")
    lines.append("|---------|-------------|")
    lines.append("| lon (normalized) | Longitude position |")
    lines.append("| lat (normalized) | Latitude position |")
    lines.append("| speed (normalized) | Speed over ground |")
    lines.append("| sin_course | Course direction (sin) |")
    lines.append("| cos_course | Course direction (cos) |")
    lines.append("| is_virtual | 0 = observed, 1 = LSTM-predicted |")
    lines.append("| vessel_id | 0 = vessel A, 1 = vessel B |")
    lines.append("| time_norm | Normalized time step [0, 1] |")
    lines.append("")
    lines.append("### 2.4 GCN Model")
    lines.append("")
    lines.append(f"- **GCN Layers**: {model_info.get('num_gcn_layers', 3)}")
    lines.append(f"- **Hidden Dimension**: {model_info.get('hidden_dim', 64)}")
    lines.append(f"- **Parameters**: {model_info.get('parameters', 'N/A'):,}")
    lines.append(f"- **Dropout**: {model_info.get('dropout', 0.3)}")
    lines.append("- **Node Classifier**: GCN → BatchNorm → ReLU → MLP → 3 classes")
    lines.append("- **Graph Classifier**: Mean pooling → MLP → sigmoid → binary")
    lines.append("")
    lines.append("### 2.5 Node Classification Categories")
    lines.append("")
    lines.append(f"| Class | Label | Distance Threshold |")
    lines.append(f"|-------|-------|--------------------|")
    lines.append(f"| 0 | Safe | > {dataset_info.get('warning_dist_m', 5000)}m |")
    lines.append(f"| 1 | Warning | {dataset_info.get('collision_dist_m', 2000)}–{dataset_info.get('warning_dist_m', 5000)}m |")
    lines.append(f"| 2 | Collision | < {dataset_info.get('collision_dist_m', 2000)}m |")
    lines.append("")
    
    # ── Dataset ──────────────────────────────────────────────────────
    lines.append("## 3. Dataset")
    lines.append("")
    lines.append(f"- **Source**: Raw AIS vessel positions ({dataset_info.get('region', 'Aegean Sea')})")
    lines.append(f"- **Vessel pairs**: Identified from proximity event records")
    lines.append(f"- **Time alignment**: Linear interpolation at {dataset_info.get('resample_interval_s', 120)}s intervals")
    lines.append(f"- **Total graphs**: {dataset_info.get('total_graphs', 'N/A')}")
    lines.append(f"- **Train / Val / Test**: {dataset_info.get('train_graphs', '?')} / "
                  f"{dataset_info.get('val_graphs', '?')} / {dataset_info.get('test_graphs', '?')}")
    lines.append(f"- **Split strategy**: By vessel pair (no leakage)")
    lines.append("")
    
    # ── Results ──────────────────────────────────────────────────────
    lines.append("## 4. Test Set Results")
    lines.append("")
    lines.append("### 4.1 Graph-Level Collision Detection (Binary)")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("|--------|-------|")
    lines.append(f"| Accuracy | {test_metrics['graph_accuracy']:.4f} |")
    lines.append(f"| Precision | {test_metrics['graph_precision']:.4f} |")
    lines.append(f"| Recall | {test_metrics['graph_recall']:.4f} |")
    lines.append(f"| F1 Score | {test_metrics['graph_f1']:.4f} |")
    auc_val = test_metrics.get('graph_auc', float('nan'))
    if not np.isnan(auc_val):
        lines.append(f"| ROC-AUC | {auc_val:.4f} |")
    ap_val = test_metrics.get('graph_ap', float('nan'))
    if not np.isnan(ap_val):
        lines.append(f"| Average Precision | {ap_val:.4f} |")
    lines.append("")
    
    # Confusion matrix
    cm = confusion_matrix(test_details['graph_labels'], test_details['graph_preds'])
    lines.append("**Confusion Matrix (Graph-Level):**")
    lines.append("")
    lines.append("```")
    lines.append("              Predicted")
    lines.append("              Safe   Collision")
    if cm.shape == (2, 2):
        lines.append(f"Actual Safe      {cm[0,0]:5d}   {cm[0,1]:5d}")
        lines.append(f"       Collision  {cm[1,0]:5d}   {cm[1,1]:5d}")
    else:
        lines.append(f"  {cm}")
    lines.append("```")
    lines.append("")
    
    lines.append("### 4.2 Node-Level Classification (3-class)")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("|--------|-------|")
    lines.append(f"| Accuracy | {test_metrics['node_accuracy']:.4f} |")
    lines.append(f"| Macro F1 | {test_metrics['node_f1_macro']:.4f} |")
    lines.append(f"| Weighted F1 | {test_metrics['node_f1_weighted']:.4f} |")
    lines.append("")
    
    # Node classification report
    lines.append("**Per-Class Node Classification Report:**")
    lines.append("")
    lines.append("```")
    report = classification_report(
        test_details['node_labels'], test_details['node_preds'],
        target_names=['Safe', 'Warning', 'Collision'],
        zero_division=0
    )
    lines.append(report)
    lines.append("```")
    lines.append("")
    
    # ── Early Warning Analysis ───────────────────────────────────────
    lines.append("## 5. Early Warning Analysis")
    lines.append("")
    lines.append("**Key Research Question**: At which prediction horizon (number of virtual nodes)")
    lines.append("can the GCN reliably detect an impending collision?")
    lines.append("")
    lines.append("- *Too early* (few virtual nodes): insufficient predicted trajectory → low accuracy")
    lines.append("- *Too late* (many virtual nodes): collision imminent → prediction less useful")
    lines.append("- **Sweet spot**: earliest horizon with reliable detection")
    lines.append("")
    lines.append("| Horizon (h) | Accuracy | Precision | Recall | F1 | AUC | Node Acc@h |")
    lines.append("|-------------|----------|-----------|--------|------|-----|------------|")
    
    for h in sorted(early_warning.keys()):
        ew = early_warning[h]
        auc_str = f"{ew['graph_auc']:.4f}" if not np.isnan(ew.get('graph_auc', float('nan'))) else "N/A"
        node_str = f"{ew['node_accuracy_at_h']:.4f}" if not np.isnan(ew.get('node_accuracy_at_h', float('nan'))) else "N/A"
        lines.append(
            f"| h={h} | {ew['graph_accuracy']:.4f} | {ew['graph_precision']:.4f} | "
            f"{ew['graph_recall']:.4f} | {ew['graph_f1']:.4f} | {auc_str} | {node_str} |"
        )
    lines.append("")
    
    # Interpretation
    lines.append("### Interpretation")
    lines.append("")
    # Find best h by F1
    best_h = max(early_warning.keys(), key=lambda h: early_warning[h]['graph_f1'])
    best_f1 = early_warning[best_h]['graph_f1']
    lines.append(f"- **Best F1**: h={best_h} with F1={best_f1:.4f}")
    
    # Find minimum h with reasonable F1 (>0.5 or best available)
    min_useful_h = None
    for h in sorted(early_warning.keys()):
        if early_warning[h]['graph_f1'] > 0.4:
            min_useful_h = h
            break
    if min_useful_h:
        lines.append(f"- **Earliest useful horizon**: h={min_useful_h} "
                      f"(F1={early_warning[min_useful_h]['graph_f1']:.4f})")
    lines.append(f"- **Full horizon** (h={max(early_warning.keys())}): "
                  f"F1={early_warning[max(early_warning.keys())]['graph_f1']:.4f}")
    lines.append("")
    
    # ── Training History ─────────────────────────────────────────────
    lines.append("## 6. Training Details")
    lines.append("")
    lines.append(f"- **Epochs trained**: {len(train_history.get('train_loss', []))}")
    lines.append(f"- **Best validation loss**: {min(train_history.get('val_loss', [float('inf')])):.6f}")
    best_f1_hist = max(train_history.get('val_graph_f1', [0.0]))
    lines.append(f"- **Best validation Graph F1**: {best_f1_hist:.4f}")
    lines.append(f"- **Training time**: {train_history.get('training_time_s', 0):.1f}s")
    lines.append(f"- **Optimizer**: Adam (lr={model_info.get('lr', 1e-3)})")
    lines.append(f"- **Loss**: Weighted node CE + graph BCE")
    lines.append(f"- **Node/Graph loss weights**: {model_info.get('node_loss_weight', 0.5)} / "
                  f"{model_info.get('graph_loss_weight', 0.5)}")
    lines.append("")
    
    if train_history.get('train_loss'):
        lines.append("### Loss Curves")
        lines.append("")
        lines.append("| Epoch | Train Loss | Val Loss |")
        lines.append("|-------|-----------|----------|")
        n_show = min(len(train_history['train_loss']), 30)
        step = max(1, len(train_history['train_loss']) // n_show)
        for i in range(0, len(train_history['train_loss']), step):
            tl = train_history['train_loss'][i]
            vl = train_history['val_loss'][i] if i < len(train_history['val_loss']) else 'N/A'
            vl_str = f"{vl:.6f}" if isinstance(vl, float) else vl
            lines.append(f"| {i+1} | {tl:.6f} | {vl_str} |")
    lines.append("")
    
    # ── Conclusion ───────────────────────────────────────────────────
    lines.append("## 7. Summary & Next Steps")
    lines.append("")
    lines.append("### Key Findings")
    lines.append("")
    lines.append(f"1. The GCN achieves **{test_metrics['graph_f1']:.1%} F1** for graph-level collision detection")
    lines.append(f"2. Node-level classification (3-class) reaches **{test_metrics['node_f1_weighted']:.1%} weighted F1**")
    if min_useful_h:
        lines.append(f"3. Collision can be detected as early as **h={min_useful_h}** prediction steps "
                      f"({min_useful_h * dataset_info.get('resample_interval_s', 120) / 60:.0f} minutes ahead)")
    lines.append("")
    lines.append("### Architecture Decisions (Per Supervisor)")
    lines.append("")
    lines.append("- **GCN over GAT**: Symmetric normalization sufficient for this structured graph")
    lines.append("  (regular temporal + cross-vessel topology)")
    lines.append("- **Virtual nodes**: LSTM-predicted positions enable future collision assessment")
    lines.append("- **Per-node scoring**: GCN matrix produces collision risk for every time step")
    lines.append("")
    lines.append("### Potential Next Steps")
    lines.append("")
    lines.append("- Experiment with deeper GCN (more layers) or wider hidden dimensions")
    lines.append("- Add edge features (relative distance, relative heading)")
    lines.append("- Try variable partial path lengths (k < 10) to test with even less information")
    lines.append("- Integrate attention-based readout for graph-level classification")
    lines.append("- Evaluate on unseen vessel traffic scenarios")
    lines.append("")
    
    # Write
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    
    print(f"\nResults report saved to {output_path}")


# ═══════════════════════════════════════════════════════════════════════
# Main training pipeline
# ═══════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Train GCN for collision prediction")
    parser.add_argument('--data-dir', type=str, default='data/processed/collision_graphs',
                        help='Directory with pre-built graph datasets')
    parser.add_argument('--hidden-dim', type=int, default=64, help='GCN hidden dimension')
    parser.add_argument('--num-layers', type=int, default=3, help='Number of GCN layers')
    parser.add_argument('--dropout', type=float, default=0.3, help='Dropout rate')
    parser.add_argument('--lr', type=float, default=5e-4, help='Learning rate')
    parser.add_argument('--epochs', type=int, default=60, help='Max training epochs')
    parser.add_argument('--patience', type=int, default=15, help='Early stopping patience')
    parser.add_argument('--node-loss-weight', type=float, default=0.4,
                        help='Weight for node classification loss')
    parser.add_argument('--graph-loss-weight', type=float, default=0.6,
                        help='Weight for graph classification loss')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    # ── Check if dataset exists, if not build it ─────────────────────
    if not os.path.exists(os.path.join(args.data_dir, 'train_graphs.pt')):
        print("\nGraph dataset not found. Building it now...")
        print("Running: python -m src.data.build_collision_dataset")
        import subprocess
        result = subprocess.run(
            [sys.executable, '-m', 'src.data.build_collision_dataset'],
            cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        )
        if result.returncode != 0:
            print("ERROR: Dataset building failed")
            return
    
    # ── Load dataset ─────────────────────────────────────────────────
    print("\n" + "="*60)
    print("Loading graph dataset...")
    print("="*60)
    train_graphs, val_graphs, test_graphs = load_graph_dataset(args.data_dir)
    
    if len(train_graphs) == 0:
        print("ERROR: No training graphs available")
        return
    
    # Load dataset metadata
    meta_path = os.path.join(args.data_dir, 'metadata.json')
    dataset_info = {}
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            dataset_info = json.load(f)
    
    # ── Class weights for imbalanced node labels ─────────────────────
    node_class_weights = compute_class_weights(train_graphs, device=device)
    
    # ── Create model ─────────────────────────────────────────────────
    node_feat_dim = train_graphs[0]['node_features'].shape[1]
    model = create_collision_gcn(
        node_feat_dim=node_feat_dim,
        hidden_dim=args.hidden_dim,
        num_gcn_layers=args.num_layers,
        num_node_classes=3,
        dropout=args.dropout
    ).to(device)
    
    print(f"\nCollisionGCN:")
    print(f"  Node features:  {node_feat_dim}")
    print(f"  Hidden dim:     {args.hidden_dim}")
    print(f"  GCN layers:     {args.num_layers}")
    print(f"  Parameters:     {model.count_parameters():,}")
    
    # ── Losses and optimizer ─────────────────────────────────────────
    node_criterion = nn.CrossEntropyLoss(weight=node_class_weights)
    
    # Compute pos_weight for graph loss (handle class imbalance)
    n_pos = sum(1 for g in train_graphs if g['graph_label'].item() == 1)
    n_neg = len(train_graphs) - n_pos
    pos_weight = torch.tensor([min(n_neg / max(n_pos, 1), 3.0)], device=device)
    print(f"\nGraph pos_weight: {pos_weight.item():.2f} (neg/pos = {n_neg}/{n_pos})")
    graph_criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    
    optimizer = Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=7)
    
    # ── Training loop ────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"Training for up to {args.epochs} epochs...")
    print(f"{'='*60}\n")
    
    best_val_f1 = 0.0
    patience_counter = 0
    history = {'train_loss': [], 'val_loss': [], 'val_graph_f1': []}
    
    checkpoint_path = 'checkpoints/gcn_collision_best.pt'
    os.makedirs('checkpoints', exist_ok=True)
    
    start_time = time.time()
    
    for epoch in range(1, args.epochs + 1):
        # Train
        train_stats = train_epoch(
            model, train_graphs, optimizer,
            node_criterion, graph_criterion, device,
            args.node_loss_weight, args.graph_loss_weight
        )
        
        # Validate
        val_metrics, _ = evaluate(
            model, val_graphs,
            node_criterion, graph_criterion, device,
            args.node_loss_weight, args.graph_loss_weight
        )
        
        scheduler.step(val_metrics['loss'])
        
        history['train_loss'].append(train_stats['loss'])
        history['val_loss'].append(val_metrics['loss'])
        history['val_graph_f1'].append(val_metrics['graph_f1'])
        
        lr_now = optimizer.param_groups[0]['lr']
        print(f"Epoch {epoch:3d}/{args.epochs} | "
              f"Train: {train_stats['loss']:.4f} | "
              f"Val: {val_metrics['loss']:.4f} | "
              f"Graph F1: {val_metrics['graph_f1']:.4f} | "
              f"Node F1: {val_metrics['node_f1_macro']:.4f} | "
              f"lr={lr_now:.2e}")
        
        # Early stopping on validation graph F1 (maximize)
        if val_metrics['graph_f1'] > best_val_f1:
            best_val_f1 = val_metrics['graph_f1']
            patience_counter = 0
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'val_f1': best_val_f1,
                'val_metrics': val_metrics,
                'args': vars(args),
            }, checkpoint_path)
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"\nEarly stopping at epoch {epoch}")
                break
    
    training_time = time.time() - start_time
    history['training_time_s'] = training_time
    print(f"\nTraining complete in {training_time:.1f}s")
    print(f"Best val Graph F1: {best_val_f1:.4f}")
    
    # ── Load best model ──────────────────────────────────────────────
    if os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Loaded best model from epoch {checkpoint['epoch']}")
    else:
        print("Warning: No checkpoint saved (F1 never improved)")
    
    # ── Final test evaluation ────────────────────────────────────────
    print(f"\n{'='*60}")
    print("Test Set Evaluation")
    print(f"{'='*60}")
    
    test_metrics, test_details = evaluate(
        model, test_graphs,
        node_criterion, graph_criterion, device,
        args.node_loss_weight, args.graph_loss_weight
    )
    
    print(f"\nGraph-Level Collision Detection:")
    print(f"  Accuracy:  {test_metrics['graph_accuracy']:.4f}")
    print(f"  Precision: {test_metrics['graph_precision']:.4f}")
    print(f"  Recall:    {test_metrics['graph_recall']:.4f}")
    print(f"  F1:        {test_metrics['graph_f1']:.4f}")
    auc = test_metrics.get('graph_auc', float('nan'))
    if not np.isnan(auc):
        print(f"  AUC:       {auc:.4f}")
    
    print(f"\nNode-Level Classification:")
    print(f"  Accuracy:     {test_metrics['node_accuracy']:.4f}")
    print(f"  Macro F1:     {test_metrics['node_f1_macro']:.4f}")
    print(f"  Weighted F1:  {test_metrics['node_f1_weighted']:.4f}")
    
    print(f"\nNode Classification Report:")
    print(classification_report(
        test_details['node_labels'], test_details['node_preds'],
        target_names=['Safe', 'Warning', 'Collision'],
        zero_division=0
    ))
    
    # ── Early Warning Analysis ───────────────────────────────────────
    print(f"\n{'='*60}")
    print("Early Warning Analysis (varying prediction horizon)")
    print(f"{'='*60}")
    
    horizon = dataset_info.get('horizon', 6)
    early_warning = early_warning_analysis(model, test_graphs, device, horizon=horizon)
    
    print(f"\n{'Horizon':<10} {'Accuracy':<10} {'Precision':<10} {'Recall':<10} {'F1':<10} {'AUC':<10}")
    print("-" * 60)
    for h in sorted(early_warning.keys()):
        ew = early_warning[h]
        auc_str = f"{ew['graph_auc']:.4f}" if not np.isnan(ew.get('graph_auc', float('nan'))) else "N/A"
        print(f"h={h:<7} {ew['graph_accuracy']:<10.4f} {ew['graph_precision']:<10.4f} "
              f"{ew['graph_recall']:<10.4f} {ew['graph_f1']:<10.4f} {auc_str:<10}")
    
    # ── Save results ─────────────────────────────────────────────────
    os.makedirs('logs', exist_ok=True)
    
    results = {
        'model': 'CollisionGCN',
        'args': vars(args),
        'training_time_s': training_time,
        'best_epoch': checkpoint.get('epoch', 0) if os.path.exists(checkpoint_path) else 0,
        'best_val_f1': best_val_f1,
        'test_metrics': {k: float(v) if not isinstance(v, str) else v 
                         for k, v in test_metrics.items()},
        'early_warning': {str(k): {kk: float(vv) for kk, vv in v.items()} 
                          for k, v in early_warning.items()},
        'history': {k: [float(x) for x in v] if isinstance(v, list) else v 
                    for k, v in history.items()},
    }
    
    results_path = 'logs/gcn_collision_results.json'
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {results_path}")
    
    # ── Generate markdown report ─────────────────────────────────────
    k_obs = train_graphs[0].get('k_obs', 10)
    H_pred = train_graphs[0].get('H_pred', 6)
    model_info = {
        'k_obs': k_obs,
        'H_pred': H_pred,
        'total_nodes': 2 * (k_obs + H_pred),
        'num_gcn_layers': args.num_layers,
        'hidden_dim': args.hidden_dim,
        'dropout': args.dropout,
        'parameters': model.count_parameters(),
        'lr': args.lr,
        'node_loss_weight': args.node_loss_weight,
        'graph_loss_weight': args.graph_loss_weight,
    }
    
    generate_results_markdown(
        test_metrics=test_metrics,
        test_details=test_details,
        early_warning=early_warning,
        train_history=history,
        model_info=model_info,
        dataset_info=dataset_info,
        output_path='docs/GNN_COLLISION_RESULTS.md'
    )
    
    print(f"\n{'='*60}")
    print("Pipeline complete!")
    print(f"  Checkpoint: {checkpoint_path}")
    print(f"  Results:    {results_path}")
    print(f"  Report:     docs/GNN_COLLISION_RESULTS.md")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
