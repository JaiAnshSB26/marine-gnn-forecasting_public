"""
Feature Leakage & Target Correlation Audit
==========================================
Supervisor directive: verify that no input features are leaking the collision
label, and study feature-target correlations rigorously.

This script:
1. Computes point-biserial correlation (each feature vs binary graph_label)
2. Analyses observed-vs-virtual node features separately
3. Shows that dist_norm on virtual nodes is a near-direct proxy for the label
4. Trains MLP with vs without suspect features to quantify leakage impact
5. Reports everything with confusion matrices

Run: python src/analysis/feature_leakage_audit.py
"""

import os, sys, json
import numpy as np
import torch
import torch.nn as nn
from scipy import stats
from sklearn.metrics import (
    f1_score, roc_auc_score, precision_score, recall_score,
    accuracy_score, confusion_matrix
)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

GRAPH_DIR = os.path.join('data', 'processed', 'collision_graphs')

FEATURE_NAMES = [
    'lon_n', 'lat_n', 'speed_n', 'sin_c', 'cos_c',
    'is_virtual', 'vessel_id', 'time_norm',
    'dist_norm', 'rel_lon', 'rel_lat'
]

SUSPECT_FEATURES = [8, 9, 10]  # dist_norm, rel_lon, rel_lat
SUSPECT_NAMES = ['dist_norm', 'rel_lon', 'rel_lat']


# ═══════════════════════════════════════════════════════════════════════
# Data loading
# ═══════════════════════════════════════════════════════════════════════

def load_graphs(split):
    path = os.path.join(GRAPH_DIR, f'{split}_graphs.pt')
    graphs = torch.load(path, weights_only=False)
    print(f"Loaded {len(graphs)} {split} graphs")
    return graphs


def extract_features_and_labels(graphs):
    """Extract flat features and labels from graph list."""
    X_list, y_list = [], []
    for g in graphs:
        feats = g['node_features']  # (32, 11)
        X_list.append(feats.numpy())
        y_list.append(int(g['graph_label'].item()))
    return np.array(X_list), np.array(y_list)


# ═══════════════════════════════════════════════════════════════════════
# 1. Point-biserial correlation: each feature × graph_label
# ═══════════════════════════════════════════════════════════════════════

def compute_feature_correlations(X_all, y_all, k_obs=10):
    """
    For each of the 11 features, compute correlation with graph_label.
    Do this separately for:
      - ALL nodes (flattened)
      - Observed nodes only (timesteps 0..k-1)
      - Virtual nodes only (timesteps k..N-1) ← the suspect region
    """
    N_per_vessel = X_all.shape[1] // 2  # 16
    n_samples = len(y_all)
    
    print("\n" + "=" * 80)
    print("FEATURE-TARGET CORRELATION ANALYSIS")
    print("=" * 80)
    print(f"Samples: {n_samples}, Positive rate: {y_all.mean():.3f}")
    print(f"Nodes per vessel: {N_per_vessel} (observed: {k_obs}, virtual: {N_per_vessel - k_obs})")
    
    regions = {
        'ALL nodes (flat mean)': (0, N_per_vessel),
        'OBSERVED nodes only (0..k-1)': (0, k_obs),
        'VIRTUAL nodes only (k..N-1)': (k_obs, N_per_vessel),
    }
    
    results = {}
    
    for region_name, (start, end) in regions.items():
        print(f"\n--- {region_name} ---")
        print(f"{'Feature':<15} {'Corr':>8} {'p-value':>12} {'|Corr|':>8}  {'Flag':>6}")
        print("-" * 55)
        
        region_corrs = {}
        for feat_idx, feat_name in enumerate(FEATURE_NAMES):
            # Average feature value across the selected node range for vessel 1 + vessel 2
            v1_feat = X_all[:, start:end, feat_idx].mean(axis=1)
            v2_feat = X_all[:, N_per_vessel + start:N_per_vessel + end, feat_idx].mean(axis=1)
            feat_avg = (v1_feat + v2_feat) / 2.0
            
            corr, pval = stats.pointbiserialr(y_all, feat_avg)
            flag = "⚠ LEAK?" if abs(corr) > 0.5 else ("  high" if abs(corr) > 0.3 else "")
            print(f"{feat_name:<15} {corr:>8.4f} {pval:>12.2e} {abs(corr):>8.4f}  {flag:>6}")
            region_corrs[feat_name] = {'corr': float(corr), 'pval': float(pval)}
        
        results[region_name] = region_corrs
    
    return results


# ═══════════════════════════════════════════════════════════════════════
# 2. Direct leakage test: min(dist_norm on virtual) vs label
# ═══════════════════════════════════════════════════════════════════════

def direct_leakage_test(X_all, y_all, k_obs=10):
    """
    The most direct test: take the minimum dist_norm_scaled on virtual nodes
    and see how well it predicts the label by itself.
    """
    print("\n" + "=" * 80)
    print("DIRECT LEAKAGE TEST: min(dist_norm on virtual nodes) vs graph_label")
    print("=" * 80)
    
    N_per_vessel = X_all.shape[1] // 2
    
    # Get min dist_norm on virtual nodes for vessel 1 (same as vessel 2)
    min_dists = []
    for i in range(len(X_all)):
        v1_virtual_dist = X_all[i, k_obs:N_per_vessel, 8]  # feature 8 = dist_norm
        min_dists.append(v1_virtual_dist.min())
    min_dists = np.array(min_dists)
    
    # Correlation
    corr, pval = stats.pointbiserialr(y_all, min_dists)
    print(f"\nCorrelation(min_dist_norm_virtual, label) = {corr:.4f}  (p={pval:.2e})")
    print(f"  Absolute correlation: {abs(corr):.4f}")
    
    if abs(corr) > 0.5:
        print("  *** STRONG CORRELATION — PROBABLE LEAKAGE ***")
    elif abs(corr) > 0.3:
        print("  ** MODERATE CORRELATION — SUSPICIOUS **")
    
    # Simple threshold classifier on this one feature
    print("\n--- Single-feature threshold sweep (min dist_norm on virtual) ---")
    best_f1, best_thresh = 0, 0
    for thresh in np.arange(0.01, 1.01, 0.01):
        preds = (min_dists < thresh).astype(int)
        f1 = f1_score(y_all, preds, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_thresh = thresh
    
    preds_best = (min_dists < best_thresh).astype(int)
    prec = precision_score(y_all, preds_best, zero_division=0)
    rec = recall_score(y_all, preds_best, zero_division=0)
    acc = accuracy_score(y_all, preds_best)
    cm = confusion_matrix(y_all, preds_best)
    
    # AUC: lower dist_norm → more likely collision, so use negative
    auc = roc_auc_score(y_all, -min_dists)
    
    print(f"\n  Best threshold: {best_thresh:.2f}")
    print(f"  F1:        {best_f1:.4f}")
    print(f"  Precision: {prec:.4f}")
    print(f"  Recall:    {rec:.4f}")
    print(f"  Accuracy:  {acc:.4f}")
    print(f"  AUC:       {auc:.4f}")
    print(f"\n  Confusion matrix:")
    print(f"               Pred SAFE  Pred COLL")
    print(f"  Act SAFE     {cm[0,0]:>8}   {cm[0,1]:>8}")
    print(f"  Act COLL     {cm[1,0]:>8}   {cm[1,1]:>8}")
    
    return {
        'correlation': float(corr),
        'pval': float(pval),
        'single_feature_f1': float(best_f1),
        'single_feature_auc': float(auc),
        'single_feature_threshold': float(best_thresh),
        'confusion_matrix': cm.tolist()
    }


# ═══════════════════════════════════════════════════════════════════════
# 3. Also test: mean dist_norm over ALL nodes and over OBSERVED nodes
# ═══════════════════════════════════════════════════════════════════════

def observed_vs_virtual_leakage(X_all, y_all, k_obs=10):
    """Compare leakage from observed vs virtual dist features separately."""
    print("\n" + "=" * 80)
    print("OBSERVED vs VIRTUAL NODE LEAKAGE COMPARISON")
    print("=" * 80)
    
    N_per_vessel = X_all.shape[1] // 2
    
    for region, (start, end), label in [
        ("OBSERVED", (0, k_obs), "Observed (real data, no prediction)"),
        ("VIRTUAL", (k_obs, N_per_vessel), "Virtual (LSTM predicted)"),
    ]:
        # min dist_norm in this region
        min_dists = []
        for i in range(len(X_all)):
            d = X_all[i, start:end, 8].min()
            min_dists.append(d)
        min_dists = np.array(min_dists)
        
        corr, pval = stats.pointbiserialr(y_all, min_dists)
        auc = roc_auc_score(y_all, -min_dists)
        
        # Best F1
        best_f1 = 0
        for thresh in np.arange(0.01, 1.01, 0.01):
            preds = (min_dists < thresh).astype(int)
            f1 = f1_score(y_all, preds, zero_division=0)
            best_f1 = max(best_f1, f1)
        
        print(f"\n  {label}:")
        print(f"    Corr(min_dist, label) = {corr:.4f}  (p={pval:.2e})")
        print(f"    AUC (single feature):   {auc:.4f}")
        print(f"    Best F1 (threshold):    {best_f1:.4f}")


# ═══════════════════════════════════════════════════════════════════════
# 4. MLP ablation: train WITH vs WITHOUT suspect features
# ═══════════════════════════════════════════════════════════════════════

class AblationMLP(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 1)
        )
    def forward(self, x):
        return self.net(x).squeeze(-1)


def flatten_with_mask(X_all, mask_features=None):
    """Flatten graph features, optionally zeroing out suspect features."""
    X_flat = X_all.copy().reshape(X_all.shape[0], -1)
    
    if mask_features is not None:
        # Zero out specific feature indices across all 32 nodes
        n_feats = 11
        for feat_idx in mask_features:
            for node in range(32):
                col = node * n_feats + feat_idx
                X_flat[:, col] = 0.0
    
    return X_flat.astype(np.float32)


def oversample_train(X, y, target_ratio=0.4):
    """Oversample positive class in training set."""
    pos_mask = y == 1
    neg_mask = y == 0
    n_pos = pos_mask.sum()
    n_neg = neg_mask.sum()
    target_pos = int(n_neg * target_ratio / (1 - target_ratio))
    
    if target_pos <= n_pos:
        return X, y
    
    extra_needed = target_pos - n_pos
    pos_indices = np.where(pos_mask)[0]
    extra_indices = np.random.choice(pos_indices, size=extra_needed, replace=True)
    
    X_out = np.concatenate([X, X[extra_indices]])
    y_out = np.concatenate([y, y[extra_indices]])
    
    # Shuffle
    perm = np.random.permutation(len(X_out))
    return X_out[perm], y_out[perm]


def train_and_evaluate_mlp(X_train, y_train, X_val, y_val, X_test, y_test,
                            label="MLP", max_epochs=100, patience=15):
    """Train MLP and return test metrics."""
    device = 'cpu'
    
    # Oversample training set
    X_train_os, y_train_os = oversample_train(X_train, y_train)
    
    input_dim = X_train.shape[1]
    model = AblationMLP(input_dim).to(device)
    
    # pos_weight for BCE
    n_pos = (y_train_os == 1).sum()
    n_neg = (y_train_os == 0).sum()
    pos_weight = torch.tensor([min(n_neg / max(n_pos, 1), 3.0)])
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-4)
    
    X_tr_t = torch.tensor(X_train_os)
    y_tr_t = torch.tensor(y_train_os, dtype=torch.float32)
    X_val_t = torch.tensor(X_val)
    y_val_t = torch.tensor(y_val, dtype=torch.float32)
    
    best_val_f1 = 0
    wait = 0
    best_state = None
    
    for epoch in range(max_epochs):
        model.train()
        # Mini-batch training
        perm = torch.randperm(len(X_tr_t))
        losses = []
        for i in range(0, len(X_tr_t), 64):
            idx = perm[i:i+64]
            logits = model(X_tr_t[idx])
            loss = criterion(logits, y_tr_t[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        
        # Validation
        model.eval()
        with torch.no_grad():
            val_logits = model(X_val_t)
            val_preds = (torch.sigmoid(val_logits) > 0.5).long().numpy()
            val_f1 = f1_score(y_val, val_preds, zero_division=0)
        
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            wait = 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    
    # Evaluate on test
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        X_test_t = torch.tensor(X_test)
        test_logits = model(X_test_t)
        test_probs = torch.sigmoid(test_logits).numpy()
        test_preds = (test_probs > 0.5).astype(int)
    
    f1 = f1_score(y_test, test_preds, zero_division=0)
    auc = roc_auc_score(y_test, test_probs)
    prec = precision_score(y_test, test_preds, zero_division=0)
    rec = recall_score(y_test, test_preds, zero_division=0)
    acc = accuracy_score(y_test, test_preds)
    cm = confusion_matrix(y_test, test_preds)
    
    return {
        'label': label,
        'f1': float(f1),
        'auc': float(auc),
        'precision': float(prec),
        'recall': float(rec),
        'accuracy': float(acc),
        'confusion_matrix': cm.tolist(),
        'best_val_f1': float(best_val_f1),
        'epochs': epoch + 1
    }


def run_mlp_ablation(train_graphs, val_graphs, test_graphs):
    """Train MLP in 4 configurations to isolate leakage."""
    print("\n" + "=" * 80)
    print("MLP ABLATION: WITH vs WITHOUT SUSPECT FEATURES")
    print("=" * 80)
    
    X_train_all, y_train = extract_features_and_labels(train_graphs)
    X_val_all, y_val = extract_features_and_labels(val_graphs)
    X_test_all, y_test = extract_features_and_labels(test_graphs)
    
    configs = [
        ("ALL 11 features (original)", None),
        ("WITHOUT dist_norm (#8)", [8]),
        ("WITHOUT rel_lon, rel_lat (#9,#10)", [9, 10]),
        ("WITHOUT dist_norm + rel_lon + rel_lat (#8,#9,#10)", [8, 9, 10]),
        ("ONLY dist_norm + rel_lon + rel_lat", 'only_suspect'),
    ]
    
    results = []
    for config_name, mask in configs:
        print(f"\n{'─' * 60}")
        print(f"Config: {config_name}")
        print(f"{'─' * 60}")
        
        if mask == 'only_suspect':
            # Keep ONLY features 8, 9, 10 — zero everything else
            non_suspect = [i for i in range(11) if i not in SUSPECT_FEATURES]
            X_train_flat = flatten_with_mask(X_train_all, non_suspect)
            X_val_flat = flatten_with_mask(X_val_all, non_suspect)
            X_test_flat = flatten_with_mask(X_test_all, non_suspect)
        else:
            X_train_flat = flatten_with_mask(X_train_all, mask)
            X_val_flat = flatten_with_mask(X_val_all, mask)
            X_test_flat = flatten_with_mask(X_test_all, mask)
        
        metrics = train_and_evaluate_mlp(
            X_train_flat, y_train,
            X_val_flat, y_val,
            X_test_flat, y_test,
            label=config_name
        )
        results.append(metrics)
        
        cm = np.array(metrics['confusion_matrix'])
        print(f"\n  F1:        {metrics['f1']:.4f}")
        print(f"  AUC:       {metrics['auc']:.4f}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall:    {metrics['recall']:.4f}")
        print(f"  Accuracy:  {metrics['accuracy']:.4f}")
        print(f"  Confusion matrix:")
        print(f"               Pred SAFE  Pred COLL")
        print(f"  Act SAFE     {cm[0,0]:>8}   {cm[0,1]:>8}")
        print(f"  Act COLL     {cm[1,0]:>8}   {cm[1,1]:>8}")
    
    # Summary table
    print("\n" + "=" * 80)
    print("ABLATION SUMMARY")
    print("=" * 80)
    print(f"\n{'Config':<50} {'F1':>6} {'AUC':>6} {'Prec':>6} {'Rec':>6}")
    print("-" * 80)
    for r in results:
        print(f"{r['label']:<50} {r['f1']:>6.3f} {r['auc']:>6.3f} {r['precision']:>6.3f} {r['recall']:>6.3f}")
    
    return results


# ═══════════════════════════════════════════════════════════════════════
# 5. Feature distribution analysis
# ═══════════════════════════════════════════════════════════════════════

def feature_distributions(X_all, y_all, k_obs=10):
    """Show mean feature values for positive vs negative samples."""
    print("\n" + "=" * 80)
    print("FEATURE DISTRIBUTIONS: Collision vs Safe (virtual nodes only)")
    print("=" * 80)
    
    N_per_vessel = X_all.shape[1] // 2
    pos_mask = y_all == 1
    neg_mask = y_all == 0
    
    print(f"\n{'Feature':<15} {'Safe mean':>10} {'Coll mean':>10} {'Diff':>10} {'Effect size':>12}")
    print("-" * 60)
    
    for feat_idx, feat_name in enumerate(FEATURE_NAMES):
        # Virtual nodes only, vessel 1
        safe_vals = X_all[neg_mask, k_obs:N_per_vessel, feat_idx].mean(axis=1)
        coll_vals = X_all[pos_mask, k_obs:N_per_vessel, feat_idx].mean(axis=1)
        
        safe_mean = safe_vals.mean()
        coll_mean = coll_vals.mean()
        diff = coll_mean - safe_mean
        
        # Cohen's d
        pooled_std = np.sqrt((safe_vals.std()**2 + coll_vals.std()**2) / 2)
        d = diff / max(pooled_std, 1e-8)
        
        flag = " ← HUGE" if abs(d) > 1.5 else (" ← large" if abs(d) > 0.8 else "")
        print(f"{feat_name:<15} {safe_mean:>10.4f} {coll_mean:>10.4f} {diff:>10.4f} {d:>10.2f}  {flag}")


# ═══════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════

def main():
    np.random.seed(42)
    torch.manual_seed(42)
    
    print("=" * 80)
    print("FEATURE LEAKAGE & TARGET CORRELATION AUDIT")
    print("Supervisor directive: verify no input features leak the collision target")
    print("=" * 80)
    
    # Load all splits
    train_graphs = load_graphs('train')
    val_graphs = load_graphs('val')
    test_graphs = load_graphs('test')
    
    # Use test set for correlation analysis
    X_test_all, y_test = extract_features_and_labels(test_graphs)
    
    # Determine k_obs from first graph
    k_obs = test_graphs[0].get('k_obs', 10)
    print(f"\nk_obs (observed steps): {k_obs}")
    print(f"N per vessel: {X_test_all.shape[1] // 2}")
    print(f"Features per node: {X_test_all.shape[2]}")
    
    # ── 1. Feature-target correlations ──
    corr_results = compute_feature_correlations(X_test_all, y_test, k_obs)
    
    # ── 2. Direct leakage test ──
    leak_results = direct_leakage_test(X_test_all, y_test, k_obs)
    
    # ── 3. Observed vs virtual comparison ──
    observed_vs_virtual_leakage(X_test_all, y_test, k_obs)
    
    # ── 4. Feature distributions ──
    feature_distributions(X_test_all, y_test, k_obs)
    
    # ── 5. MLP ablation ──
    ablation_results = run_mlp_ablation(train_graphs, val_graphs, test_graphs)
    
    # ══════════════════════════════════════════════════════════════════
    # FINAL VERDICT
    # ══════════════════════════════════════════════════════════════════
    print("\n" + "=" * 80)
    print("FINAL VERDICT")
    print("=" * 80)
    
    # Compare all-features MLP vs no-suspect-features MLP
    all_feat_f1 = ablation_results[0]['f1']
    no_suspect_f1 = ablation_results[3]['f1']  # without #8,#9,#10
    only_suspect_f1 = ablation_results[4]['f1']
    
    drop = all_feat_f1 - no_suspect_f1
    
    print(f"\n  MLP with ALL features:                  F1 = {all_feat_f1:.4f}")
    print(f"  MLP WITHOUT dist/rel features (#8,9,10): F1 = {no_suspect_f1:.4f}")
    print(f"  MLP with ONLY dist/rel features:         F1 = {only_suspect_f1:.4f}")
    print(f"  F1 drop when removing suspect features:  {drop:+.4f}")
    
    single_feat_f1 = leak_results['single_feature_f1']
    single_feat_auc = leak_results['single_feature_auc']
    
    print(f"\n  Single-feature classifier (min dist_norm on virtual):")
    print(f"    F1 = {single_feat_f1:.4f}, AUC = {single_feat_auc:.4f}")
    print(f"    Correlation with label: {leak_results['correlation']:.4f}")
    
    if abs(leak_results['correlation']) > 0.5 and single_feat_f1 > 0.5:
        print(f"\n  *** LEAKAGE CONFIRMED ***")
        print(f"  The dist_norm feature on virtual nodes is a near-direct proxy")
        print(f"  for the collision label. The MLP's high F1 is largely driven")
        print(f"  by this leaked information.")
    elif abs(leak_results['correlation']) > 0.3:
        print(f"\n  ** PARTIAL LEAKAGE — suspect features carry moderate signal **")
    else:
        print(f"\n  No significant leakage detected in distance features.")
    
    if drop > 0.15:
        print(f"\n  *** CRITICAL: Removing suspect features drops F1 by {drop:.3f} ***")
        print(f"  This confirms the MLP's performance heavily depends on features")
        print(f"  that are derived from the same predicted distances used for labelling.")
    elif drop > 0.05:
        print(f"\n  ** MODERATE: Removing suspect features drops F1 by {drop:.3f} **")
    else:
        print(f"\n  Removing suspect features has minimal impact ({drop:.3f}).")
        print(f"  The model relies on other features. No critical leakage.")
    
    # Save results
    all_results = {
        'correlation_test': leak_results,
        'ablation': [r for r in ablation_results],
    }
    
    os.makedirs('logs', exist_ok=True)
    with open('logs/feature_leakage_audit.json', 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\n  Results saved to logs/feature_leakage_audit.json")


if __name__ == '__main__':
    main()
