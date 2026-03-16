"""
Quick Model Comparison Script

Compares old vs new LSTM models to see if improvements helped.
Run with: python src/compare_models.py
"""

import os
import json
import glob

def load_results(pattern):
    """Load all result files matching pattern."""
    files = glob.glob(pattern)
    results = []
    for f in files:
        with open(f, 'r') as fp:
            data = json.load(fp)
            data['file'] = os.path.basename(f)
            results.append(data)
    return results

def main():
    print("="*80)
    print("MODEL COMPARISON")
    print("="*80)
    
    # Load all seq2seq results
    results = load_results("logs/seq2seq*.json")
    
    if not results:
        print("\nNo seq2seq results found in logs/")
        return
    
    print(f"\nFound {len(results)} trained models:\n")
    
    # Sort by training time (newest first)
    results.sort(key=lambda x: x.get('training_time_s', 0), reverse=True)
    
    for i, res in enumerate(results, 1):
        print(f"\n{'='*80}")
        print(f"Model {i}: {res['file']}")
        print(f"{'='*80}")
        
        if 'args' in res:
            args = res['args']
            print(f"\nHyperparameters:")
            print(f"  Hidden size: {args.get('hidden_size', 'N/A')}")
            print(f"  Num layers: {args.get('num_layers', 'N/A')}")
            print(f"  Dropout: {args.get('dropout', 'N/A')}")
            print(f"  Epochs: {args.get('epochs', 'N/A')}")
            print(f"  Batch size: {args.get('batch_size', 'N/A')}")
            print(f"  Learning rate: {args.get('lr', 'N/A')}")
        
        if 'metrics' in res:
            metrics = res['metrics']
            print(f"\nPerformance:")
            print(f"  ADE: {metrics.get('ade_m', 'N/A'):.1f} m")
            print(f"  FDE: {metrics.get('fde_m', 'N/A'):.1f} m")
            print(f"  Speed MAE: {metrics.get('speed_mae', 'N/A'):.3f} knots")
            print(f"  Course MAE: {metrics.get('course_mae_deg', 'N/A'):.1f}°")
        
        print(f"\nTraining:")
        print(f"  Best epoch: {res.get('best_epoch', 'N/A')}")
        print(f"  Best val loss: {res.get('best_val_loss', 'N/A'):.6f}")
        print(f"  Test loss: {res.get('test_loss', 'N/A'):.6f}")
        print(f"  Training time: {res.get('training_time_s', 0):.1f}s")
    
    # Find best model
    print("\n" + "="*80)
    print("BEST MODELS")
    print("="*80)
    
    if all('metrics' in r for r in results):
        best_ade = min(results, key=lambda x: x['metrics']['ade_m'])
        best_fde = min(results, key=lambda x: x['metrics']['fde_m'])
        
        print(f"\nBest ADE: {best_ade['metrics']['ade_m']:.1f}m")
        print(f"  File: {best_ade['file']}")
        print(f"  Hidden: {best_ade['args']['hidden_size']}, Layers: {best_ade['args']['num_layers']}")
        
        print(f"\nBest FDE: {best_fde['metrics']['fde_m']:.1f}m")
        print(f"  File: {best_fde['file']}")
        print(f"  Hidden: {best_fde['args']['hidden_size']}, Layers: {best_fde['args']['num_layers']}")
        
        # Compare to baseline
        print("\n" + "="*80)
        print("COMPARISON TO KINEMATIC BASELINE")
        print("="*80)
        
        # Try to load baseline
        baseline_file = "logs/multistep_eval_h6.json"
        if os.path.exists(baseline_file):
            with open(baseline_file, 'r') as f:
                baseline = json.load(f)
            
            if 'kinematic' in baseline:
                k_ade = baseline['kinematic']['ade_m']
                k_fde = baseline['kinematic']['fde_m']
                
                best_model = best_ade  # Use best ADE model for comparison
                lstm_ade = best_model['metrics']['ade_m']
                lstm_fde = best_model['metrics']['fde_m']
                
                print(f"\nKinematic Baseline:")
                print(f"  ADE: {k_ade:.1f}m")
                print(f"  FDE: {k_fde:.1f}m")
                
                print(f"\nBest LSTM (ADE):")
                print(f"  ADE: {lstm_ade:.1f}m ({100*(k_ade-lstm_ade)/k_ade:+.1f}%)")
                print(f"  FDE: {lstm_fde:.1f}m ({100*(k_fde-lstm_fde)/k_fde:+.1f}%)")
                
                if lstm_ade < k_ade and lstm_fde < k_fde:
                    print("\n✓ LSTM beats kinematic on BOTH metrics!")
                elif lstm_ade < k_ade:
                    print("\n⚠ LSTM better on ADE, but worse on FDE")
                elif lstm_fde < k_fde:
                    print("\n⚠ LSTM better on FDE, but worse on ADE")
                else:
                    print("\n✗ LSTM worse than kinematic on both metrics")

if __name__ == "__main__":
    main()
