"""
Evaluate RL agent vs no-action baseline and generate comparison report.

Run with: python -m src.rl.evaluate_rl
"""

import os
import sys
import json
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.rl.environment import MaritimeCollisionAvoidanceEnv, generate_training_scenarios
from src.rl.dqn_agent import DQNAgent
from src.rl.train_rl import evaluate_agent, evaluate_no_action_baseline


def main():
    print("=" * 70)
    print("RL Collision Avoidance — Evaluation & Comparison")
    print("=" * 70)

    seed = 42
    device = 'cpu'

    env = MaritimeCollisionAvoidanceEnv(max_steps=30, seed=seed)

    # Load best agent
    agent = DQNAgent(state_dim=env.STATE_DIM, n_actions=env.N_ACTIONS, device=device)
    ckpt_path = os.path.join('checkpoints', 'rl_dqn_best.pt')
    if not os.path.exists(ckpt_path):
        print(f"Checkpoint not found at {ckpt_path}")
        return
    agent.load(ckpt_path)
    print(f"Loaded best agent from {ckpt_path}")

    # Generate diverse test scenarios
    print("\n1. Generating test scenarios...")
    test_scenarios = generate_training_scenarios(n_scenarios=500, seed=seed + 5555)

    # Evaluate RL agent
    print("\n2. Evaluating RL Agent...")
    rl_results = evaluate_agent(env, agent, test_scenarios, verbose=True)

    # Evaluate no-action baseline
    print("\n3. Evaluating No-Action Baseline (vessels maintain course)...")
    baseline_results = evaluate_no_action_baseline(env, test_scenarios)
    print(f"  Avg Reward:        {baseline_results['avg_reward']:.1f}")
    print(f"  Collision Rate:    {baseline_results['collision_rate']:.2%}")
    print(f"  Safe Rate:         {baseline_results['safe_rate']:.2%}")
    print(f"  Avg Min Distance:  {baseline_results['avg_min_distance']:.0f} m")
    print(f"  Outcomes: {baseline_results['outcomes']}")

    # Real collision scenarios
    real_results = None
    real_baseline = None
    graph_path = os.path.join('data', 'processed', 'collision_graphs', 'test_graphs.pt')
    if os.path.exists(graph_path):
        print("\n4. Evaluating on Real Collision Scenarios...")
        test_graphs = torch.load(graph_path, weights_only=False)
        collision_graphs = [g for g in test_graphs if g['graph_label'].item() == 1]
        real_scenarios = []
        for g in collision_graphs[:100]:
            try:
                scenario = env.create_scenario_from_graph(g)
                real_scenarios.append(scenario)
            except Exception:
                continue

        if real_scenarios:
            print(f"  Testing on {len(real_scenarios)} real collision scenarios")
            print("\n  RL Agent:")
            real_results = evaluate_agent(env, agent, real_scenarios, verbose=True)
            print("\n  No-Action Baseline:")
            real_baseline = evaluate_no_action_baseline(env, real_scenarios)
            print(f"  Avg Reward:        {real_baseline['avg_reward']:.1f}")
            print(f"  Collision Rate:    {real_baseline['collision_rate']:.2%}")
            print(f"  Safe Rate:         {real_baseline['safe_rate']:.2%}")
            print(f"  Avg Min Distance:  {real_baseline['avg_min_distance']:.0f} m")

    # Summary comparison
    print("\n" + "=" * 70)
    print("SUMMARY COMPARISON")
    print("=" * 70)
    print(f"\n{'Metric':<25} {'No Action':<15} {'RL Agent':<15} {'Improvement':<15}")
    print("-" * 70)

    col_rate_bl = baseline_results['collision_rate']
    col_rate_rl = rl_results['collision_rate']
    safe_bl = baseline_results['safe_rate']
    safe_rl = rl_results['safe_rate']
    dist_bl = baseline_results['avg_min_distance']
    dist_rl = rl_results['avg_min_distance']

    print(f"{'Collision Rate':<25} {col_rate_bl:<15.2%} {col_rate_rl:<15.2%} {(col_rate_bl - col_rate_rl) / max(col_rate_bl, 0.001) * 100:+.1f}%")
    print(f"{'Safe Rate':<25} {safe_bl:<15.2%} {safe_rl:<15.2%} {(safe_rl - safe_bl) / max(1 - safe_bl, 0.001) * 100:+.1f}%")
    print(f"{'Avg Min Distance (m)':<25} {dist_bl:<15.0f} {dist_rl:<15.0f} {dist_rl - dist_bl:+.0f}m")
    print(f"{'Avg Reward':<25} {baseline_results['avg_reward']:<15.1f} {rl_results['avg_reward']:<15.1f} {rl_results['avg_reward'] - baseline_results['avg_reward']:+.1f}")

    if real_results and real_baseline:
        print(f"\n{'--- Real Collision Scenarios ---'}")
        print(f"{'Collision Rate':<25} {real_baseline['collision_rate']:<15.2%} {real_results['collision_rate']:<15.2%}")
        print(f"{'Avg Min Distance (m)':<25} {real_baseline['avg_min_distance']:<15.0f} {real_results['avg_min_distance']:<15.0f}")

    # Save comparison
    comparison = {
        'random_scenarios': {
            'n_scenarios': len(test_scenarios),
            'no_action': baseline_results,
            'rl_agent': rl_results,
        },
    }
    if real_results and real_baseline:
        comparison['real_collision_scenarios'] = {
            'n_scenarios': len(real_scenarios),
            'no_action': real_baseline,
            'rl_agent': real_results,
        }

    os.makedirs('logs', exist_ok=True)
    with open('logs/rl_comparison_results.json', 'w') as f:
        json.dump(comparison, f, indent=2)
    print(f"\nComparison saved to logs/rl_comparison_results.json")


if __name__ == '__main__':
    main()
