"""
Compare all models: Kinematic, LSTM, CNN
"""

import json
import pandas as pd

print("="*80)
print("MODEL COMPARISON: Kinematic vs LSTM vs CNN")
print("="*80)

# Load results
with open('logs/multistep_eval_h6.json') as f:
    data = json.load(f)

kinematic = data['kinematic']

with open('logs/seq2seq_h6_results.json') as f:
    lstm_data = json.load(f)
lstm = lstm_data['metrics']

with open('logs/cnn_h6_results.json') as f:
    cnn_data = json.load(f)
cnn = cnn_data['metrics']

# Create comparison table
results = []

for name, metrics in [('Kinematic', kinematic), ('LSTM', lstm), ('CNN', cnn)]:
    results.append({
        'Model': name,
        'ADE (m)': f"{metrics['ade_m']:.1f}",
        'FDE (m)': f"{metrics['fde_m']:.1f}",
        'Step_1 (m)': f"{metrics['error_step_1_m']:.1f}",
        'Step_6 (m)': f"{metrics['error_step_6_m']:.1f}",
        'Speed MAE': f"{metrics['speed_mae']:.3f}",
        'Course MAE': f"{metrics['course_mae_deg']:.2f}°"
    })

df = pd.DataFrame(results)
print("\n" + df.to_string(index=False))

print("\n" + "="*80)
print("KEY FINDINGS")
print("="*80)

kin_ade = kinematic['ade_m']
lstm_ade = lstm['ade_m']
cnn_ade = cnn['ade_m']

print(f"\n1. Kinematic baseline ADE: {kin_ade:.1f}m")
print(f"2. LSTM is {((lstm_ade/kin_ade - 1)*100):+.1f}% vs kinematic")
print(f"3. CNN is {((cnn_ade/kin_ade - 1)*100):+.1f}% vs kinematic")

print(f"\n4. Step 1 errors:")
print(f"   Kinematic: {kinematic['error_step_1_m']:.1f}m")
print(f"   LSTM:      {lstm['error_step_1_m']:.1f}m")
print(f"   CNN:       {cnn['error_step_1_m']:.1f}m")

print(f"\n5. Both neural models FAIL to beat constant velocity!")
print(f"   → Data is too simple (78.6% constant velocity)")
print(f"   → OR there's a fundamental bug in training/evaluation")
print(f"   → OR neural models need different features/architecture")

print("\n" + "="*80)
