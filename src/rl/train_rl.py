"""
Train RL agent for maritime collision avoidance.

This script:
1. Creates diverse encounter scenarios (random + from real data)
2. Trains a DQN agent to learn collision avoidance maneuvers
3. Evaluates on held-out scenarios and existing collision graphs
4. Saves results and checkpoints

Run with: python -m src.rl.train_rl
"""

import os
import sys
import json
import time
import numpy as np
import torch
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.rl.environment import (
    MaritimeCollisionAvoidanceEnv, generate_training_scenarios,
    haversine_distance
)
from src.rl.dqn_agent import DQNAgent


def train(
    n_episodes: int = 5000,
    eval_every: int = 250,
    n_eval_episodes: int = 100,
    save_dir: str = 'checkpoints',
    log_dir: str = 'logs',
    seed: int = 42,
):
    """
    Train the DQN collision avoidance agent.
    """
    print("=" * 70)
    print("Maritime Collision Avoidance — RL Training (DQN)")
    print("=" * 70)

    np.random.seed(seed)
    torch.manual_seed(seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")

    # Create environment
    env = MaritimeCollisionAvoidanceEnv(
        max_steps=30,
        collision_penalty=-100.0,
        warning_penalty=-10.0,
        safe_reward=1.0,
        deviation_penalty_factor=-0.5,
        destination_bonus=20.0,
        seed=seed,
    )

    # Create agent
    agent = DQNAgent(
        state_dim=env.STATE_DIM,
        n_actions=env.N_ACTIONS,
        lr=1e-3,
        gamma=0.99,
        epsilon_start=1.0,
        epsilon_end=0.05,
        epsilon_decay=max(2000, n_episodes * 3),
        buffer_size=100_000,
        batch_size=64,
        target_update=500,
        device=device,
    )

    # Generate training scenarios
    print("\nGenerating training scenarios...")
    train_scenarios = generate_training_scenarios(n_scenarios=2000, seed=seed)

    # Also load real collision graphs if available
    real_scenarios = []
    graph_path = os.path.join('data', 'processed', 'collision_graphs', 'train_graphs.pt')
    if os.path.exists(graph_path):
        print("Loading real collision graphs for scenario generation...")
        train_graphs = torch.load(graph_path, weights_only=False)
        collision_graphs = [g for g in train_graphs if g['graph_label'].item() == 1]
        print(f"  Found {len(collision_graphs)} collision graphs")
        for g in collision_graphs[:200]:  # Use up to 200 real collision scenarios
            try:
                scenario = env.create_scenario_from_graph(g)
                real_scenarios.append(scenario)
            except Exception:
                continue
        print(f"  Created {len(real_scenarios)} real-data scenarios")

    all_scenarios = train_scenarios + real_scenarios
    print(f"Total training scenarios: {len(all_scenarios)}")

    # Generate eval scenarios (separate seed)
    eval_scenarios = generate_training_scenarios(n_scenarios=n_eval_episodes, seed=seed + 1000)

    # Training metrics
    episode_rewards = []
    episode_lengths = []
    episode_outcomes = defaultdict(int)
    eval_history = []
    best_eval_reward = -float('inf')

    print(f"\nTraining for {n_episodes} episodes...")
    print("-" * 70)

    t_start = time.time()

    for ep in range(1, n_episodes + 1):
        # Pick a random scenario
        scenario = all_scenarios[np.random.randint(len(all_scenarios))]
        state = env.reset(scenario=scenario)

        ep_reward = 0.0
        ep_steps = 0

        while not env.done:
            action = agent.select_action(state)
            next_state, reward, done, info = env.step(action)

            agent.store_transition(state, action, reward, next_state, done)
            loss = agent.train_step()

            state = next_state
            ep_reward += reward
            ep_steps += 1

        episode_rewards.append(ep_reward)
        episode_lengths.append(ep_steps)
        episode_outcomes[info.get('outcome', 'unknown')] += 1

        # Logging
        if ep % 100 == 0:
            recent_rewards = episode_rewards[-100:]
            avg_reward = np.mean(recent_rewards)
            collision_rate = sum(1 for r in recent_rewards if r < -50) / len(recent_rewards)
            elapsed = time.time() - t_start
            print(f"Ep {ep:5d} | Avg R: {avg_reward:7.1f} | "
                  f"Eps: {agent.epsilon:.3f} | "
                  f"Col Rate: {collision_rate:.2%} | "
                  f"Steps: {np.mean(episode_lengths[-100:]):.1f} | "
                  f"Time: {elapsed:.0f}s")

        # Evaluation
        if ep % eval_every == 0:
            eval_results = evaluate_agent(env, agent, eval_scenarios)
            eval_history.append({
                'episode': ep,
                **eval_results,
            })

            print(f"  >>> EVAL | Avg R: {eval_results['avg_reward']:.1f} | "
                  f"Collision: {eval_results['collision_rate']:.2%} | "
                  f"Safe: {eval_results['safe_rate']:.2%} | "
                  f"Avg Dist: {eval_results['avg_min_distance']:.0f}m")

            # Save best model
            if eval_results['avg_reward'] > best_eval_reward:
                best_eval_reward = eval_results['avg_reward']
                os.makedirs(save_dir, exist_ok=True)
                agent.save(os.path.join(save_dir, 'rl_dqn_best.pt'))
                print(f"  >>> New best model saved (R={best_eval_reward:.1f})")

    # Save final model
    os.makedirs(save_dir, exist_ok=True)
    agent.save(os.path.join(save_dir, 'rl_dqn_final.pt'))

    # Compile results
    total_time = time.time() - t_start
    print("\n" + "=" * 70)
    print("Training Complete!")
    print(f"Total time: {total_time:.1f}s ({total_time/60:.1f} min)")
    print(f"Best eval reward: {best_eval_reward:.1f}")
    print(f"Episodes: {n_episodes}")
    print(f"Final epsilon: {agent.epsilon:.4f}")
    print("-" * 70)

    # Final evaluation with more episodes
    print("\nFinal evaluation (200 episodes)...")
    final_eval_scenarios = generate_training_scenarios(n_scenarios=200, seed=seed + 9999)
    final_results = evaluate_agent(env, agent, final_eval_scenarios, verbose=True)

    # Evaluate on real collision scenarios if available
    real_eval_results = None
    if real_scenarios:
        print("\nEvaluation on real collision scenarios...")
        real_eval_results = evaluate_agent(
            env, agent,
            real_scenarios[:min(100, len(real_scenarios))],
            verbose=True
        )

    # Save results
    os.makedirs(log_dir, exist_ok=True)
    results = {
        'training': {
            'n_episodes': n_episodes,
            'total_time_s': total_time,
            'final_epsilon': float(agent.epsilon),
            'best_eval_reward': float(best_eval_reward),
            'outcome_counts': dict(episode_outcomes),
        },
        'final_eval': final_results,
        'eval_history': eval_history,
    }
    if real_eval_results:
        results['real_scenario_eval'] = real_eval_results

    results_path = os.path.join(log_dir, 'rl_dqn_results.json')
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {results_path}")

    # Save training curves
    curves = {
        'episode_rewards': [float(r) for r in episode_rewards],
        'episode_lengths': [int(l) for l in episode_lengths],
    }
    curves_path = os.path.join(log_dir, 'rl_training_curves.json')
    with open(curves_path, 'w') as f:
        json.dump(curves, f)
    print(f"Training curves saved to {curves_path}")

    return results


def evaluate_agent(env, agent, scenarios, verbose=False):
    """
    Evaluate the agent on a set of scenarios.
    
    Returns dict with aggregate metrics.
    """
    rewards = []
    min_distances = []
    outcomes = defaultdict(int)
    course_changes = []
    episode_details = []

    for scenario in scenarios:
        state = env.reset(scenario=scenario)
        ep_reward = 0.0
        ep_min_dist = float('inf')
        ep_course_changes = 0
        original_course = env.original_course

        while not env.done:
            action = agent.select_action(state, eval_mode=True)
            state, reward, done, info = env.step(action)
            ep_reward += reward

            dist = info.get('distance', float('inf'))
            if dist < ep_min_dist:
                ep_min_dist = dist

            # Track if agent changed course
            if action // 3 != 1:  # Not "go straight"
                ep_course_changes += 1

        rewards.append(ep_reward)
        min_distances.append(ep_min_dist)
        outcomes[info.get('outcome', 'unknown')] += 1
        course_changes.append(ep_course_changes)

    n = len(scenarios)
    results = {
        'avg_reward': float(np.mean(rewards)),
        'std_reward': float(np.std(rewards)),
        'avg_min_distance': float(np.mean(min_distances)),
        'collision_rate': float(outcomes.get('collision', 0) / n),
        'warning_rate': float(outcomes.get('warning', 0) / n),
        'safe_rate': float((outcomes.get('safe', 0) + outcomes.get('timeout', 0) + outcomes.get('separated', 0)) / n),
        'avg_course_changes': float(np.mean(course_changes)),
        'outcomes': dict(outcomes),
    }

    if verbose:
        print(f"  Avg Reward:        {results['avg_reward']:.1f} ± {results['std_reward']:.1f}")
        print(f"  Collision Rate:    {results['collision_rate']:.2%}")
        print(f"  Safe Rate:         {results['safe_rate']:.2%}")
        print(f"  Avg Min Distance:  {results['avg_min_distance']:.0f} m")
        print(f"  Avg Course Changes: {results['avg_course_changes']:.1f} per episode")
        print(f"  Outcomes: {dict(outcomes)}")

    return results


def evaluate_no_action_baseline(env, scenarios):
    """
    Evaluate what happens if the vessel takes NO evasive action.
    This is the baseline: both vessels maintain course and speed.
    """
    rewards = []
    min_distances = []
    outcomes = defaultdict(int)

    for scenario in scenarios:
        state = env.reset(scenario=scenario)
        ep_reward = 0.0
        ep_min_dist = float('inf')

        while not env.done:
            action = 4  # Middle action: no course change, no speed change
            state, reward, done, info = env.step(action)
            ep_reward += reward
            dist = info.get('distance', float('inf'))
            if dist < ep_min_dist:
                ep_min_dist = dist

        rewards.append(ep_reward)
        min_distances.append(ep_min_dist)
        outcomes[info.get('outcome', 'unknown')] += 1

    n = len(scenarios)
    return {
        'avg_reward': float(np.mean(rewards)),
        'collision_rate': float(outcomes.get('collision', 0) / n),
        'safe_rate': float((outcomes.get('safe', 0) + outcomes.get('timeout', 0) + outcomes.get('separated', 0)) / n),
        'avg_min_distance': float(np.mean(min_distances)),
        'outcomes': dict(outcomes),
    }


if __name__ == '__main__':
    results = train(
        n_episodes=5000,
        eval_every=250,
        n_eval_episodes=100,
        seed=42,
    )
