"""
train.py — Training loop for C-DDQN (Algorithm 1 of the paper).

Checkpoints are saved under:
    results/<results_dir>/U{num_users}_M{num_servers}/cddqn_seed{seed}_final.pt

This per-(U,M) subdirectory layout ensures that running the load sweep
(U ∈ {20,40,60,80,100}) never overwrites checkpoints from a different U.

Usage
-----
    python train.py                           # all 10 seeds, default config
    python train.py --seed 0                  # single seed
    python train.py --num_users 100 --seed 0  # U=100
    python train.py --traffic_type pareto_onoff  # Figure 11 experiment
"""

import argparse
import os
import time
import numpy as np
import yaml
import torch

from env.mec_environment import MECEnvironment
from agent.c_ddqn_agent  import CDDQNAgent


# ════════════════════════════════════════════════════════════════════════
def train(cfg: dict, seed: int = 0, results_dir: str = 'results/'):
    """
    Train C-DDQN for one seed. Returns a dict of metric arrays.

    Checkpoints are saved in:
        results_dir/U{U}_M{M}/cddqn_seed{seed}_final.pt
    so load-sweep runs for different U never collide.
    """
    np.random.seed(seed)
    torch.manual_seed(seed)
    cfg['env']['seed'] = seed

    # ── Per-(U,M) subdirectory ────────────────────────────────────────────
    U  = cfg['env']['num_users']
    M  = cfg['env']['num_servers']
    rd = os.path.join(results_dir, f'U{U}_M{M}')
    os.makedirs(rd, exist_ok=True)

    # ── Environment ───────────────────────────────────────────────────────
    env       = MECEnvironment(cfg)
    state_dim = env.get_state_dim()

    # ── Agent ──────────────────────────────────────────────────────────────
    agent = CDDQNAgent(cfg, state_dim, env)

    # ── Logging ────────────────────────────────────────────────────────────
    log = {
        'returns': [], 'c1': [], 'c2': [],
        'throughput': [], 'fairness': [], 'loss': [],
        'nu1': [], 'nu2': [],
    }

    total_steps   = cfg['training']['total_steps']
    eval_interval = cfg['training']['eval_interval']
    save_interval = cfg['training']['save_interval']
    K             = cfg['agent']['K']

    state    = env.reset()
    ep_return = 0.0
    ep_steps  = 0
    ep_c1     = []
    ep_c2     = []
    t0 = time.time()

    for step in range(1, total_steps + 1):

        # ── Action ──────────────────────────────────────────────────────
        cands = env.get_candidate_sets(K)
        action_dict, flat_actions = agent.select_action(state, cands)

        # ── Step ────────────────────────────────────────────────────────
        next_state, reward, constraints, done, info = env.step(action_dict)
        c1 = constraints['c1']
        c2 = constraints['c2']

        # ── Dual update (Eq. 33) ─────────────────────────────────────────
        agent.update_dual(c1, c2)

        # ── Augmented reward (Eq. 30) ────────────────────────────────────
        r_tilde = agent.augmented_reward(reward, c1, c2)

        # ── Store + learn ────────────────────────────────────────────────
        agent.buffer.add(state, flat_actions[0], r_tilde, next_state, float(done))
        loss = agent.learn()

        ep_return += reward
        ep_steps  += 1
        ep_c1.append(c1)
        ep_c2.append(c2)

        if loss is not None:
            log['loss'].append(loss)
        log['nu1'].append(agent.nu1)
        log['nu2'].append(agent.nu2)

        state = next_state

        # ── Periodic log ─────────────────────────────────────────────────
        if step % eval_interval == 0:
            avg_r  = ep_return / max(ep_steps, 1)
            avg_c1 = float(np.mean(ep_c1)) if ep_c1 else 0.0
            avg_c2 = float(np.mean(ep_c2)) if ep_c2 else 0.0
            avg_l  = float(np.mean(log['loss'][-eval_interval:])) \
                     if log['loss'] else 0.0

            log['returns'].append(avg_r)
            log['c1'].append(avg_c1)
            log['c2'].append(avg_c2)
            log['throughput'].append(info['throughput_Mbps'])
            log['fairness'].append(info['fairness'])

            print(f"[seed={seed}] step {step:>7d}/{total_steps} | "
                  f"return={avg_r:7.2f} | c1={avg_c1:.4f} c2={avg_c2:.4f} | "
                  f"ν₁={agent.nu1:.4f} ν₂={agent.nu2:.4f} | "
                  f"ε={agent.eps:.3f} | loss={avg_l:.4f} | "
                  f"T={info['throughput_Mbps']:.1f} Mbps | "
                  f"J={info['fairness']:.3f} | "
                  f"t={time.time()-t0:.0f}s")

            ep_return = 0.0
            ep_steps  = 0
            ep_c1     = []
            ep_c2     = []

        # ── Checkpoint ───────────────────────────────────────────────────
        if step % save_interval == 0:
            agent.save(os.path.join(rd, f'cddqn_seed{seed}_step{step}.pt'))

    # ── Final checkpoint ──────────────────────────────────────────────────
    agent.save(os.path.join(rd, f'cddqn_seed{seed}_final.pt'))
    np.save(os.path.join(rd, f'log_seed{seed}.npy'), log)
    return log


# ════════════════════════════════════════════════════════════════════════
def run_multiseed(cfg: dict, num_seeds: int, results_dir: str):
    """Train over N_seeds and print aggregated statistics."""
    all_logs = []
    for seed in range(num_seeds):
        print(f"\n{'='*60}\n  SEED {seed + 1} / {num_seeds}\n{'='*60}")
        all_logs.append(train(cfg, seed=seed, results_dir=results_dir))

    U  = cfg['env']['num_users']
    M  = cfg['env']['num_servers']
    rd = os.path.join(results_dir, f'U{U}_M{M}')

    final_c1  = [log['c1'][-1]      for log in all_logs]
    final_c2  = [log['c2'][-1]      for log in all_logs]
    final_ret = [log['returns'][-1]  for log in all_logs]
    final_J   = [log['fairness'][-1] for log in all_logs]

    print(f"\n{'='*60}\n  RESULTS  U={U}  M={M}  (N_seeds={num_seeds})\n{'='*60}")
    print(f"  c1 : {np.mean(final_c1):.4f} ± {np.std(final_c1):.4f}")
    print(f"  c2 : {np.mean(final_c2):.4f} ± {np.std(final_c2):.4f}")
    print(f"  ret: {np.mean(final_ret):.2f} ± {np.std(final_ret):.2f}")
    print(f"  J  : {np.mean(final_J):.4f} ± {np.std(final_J):.4f}")

    np.save(os.path.join(rd, 'all_logs.npy'), all_logs)
    return all_logs


# ════════════════════════════════════════════════════════════════════════
def _parse():
    p = argparse.ArgumentParser()
    p.add_argument('--config',       default='config/default.yaml')
    p.add_argument('--seed',         type=int, default=None)
    p.add_argument('--num_users',    type=int, default=None)
    p.add_argument('--num_servers',  type=int, default=None)
    p.add_argument('--traffic_type', default=None,
                   choices=['poisson', 'pareto_onoff'])
    p.add_argument('--total_steps',  type=int, default=None)
    p.add_argument('--results_dir',  default=None)
    return p.parse_args()


if __name__ == '__main__':
    args = _parse()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    if args.num_users    is not None: cfg['env']['num_users']        = args.num_users
    if args.num_servers  is not None: cfg['env']['num_servers']      = args.num_servers
    if args.traffic_type is not None: cfg['tasks']['traffic_type']   = args.traffic_type
    if args.total_steps  is not None: cfg['training']['total_steps'] = args.total_steps

    rd = args.results_dir or cfg['training']['results_dir']

    if args.seed is not None:
        train(cfg, seed=args.seed, results_dir=rd)
    else:
        run_multiseed(cfg, cfg['training']['num_seeds'], rd)
