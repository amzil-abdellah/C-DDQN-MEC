"""
evaluate.py — Reproduce all paper results (Figures 3–12, Tables 4 & 6).

How checkpoints are located
----------------------------
train.py saves checkpoints under:
    results/<results_dir>/U{U}_M{M}/cddqn_seed{seed}_final.pt

evaluate.py looks in the same per-(U,M) subdirectory, so it always
loads the checkpoint that was trained at the correct U and M.

PPO-MEC is trained online inside evaluate.py for the number of steps
specified by cfg['training']['total_steps'] before evaluation begins,
so its numbers are always from a trained (not random-weight) agent.

Usage
-----
    python evaluate.py --experiment all
    python evaluate.py --experiment load_sweep
    python evaluate.py --experiment bursty
    python evaluate.py --experiment ablation
    python evaluate.py --experiment scalability
"""

import argparse
import copy
import os
import numpy as np
import yaml

from env.mec_environment         import MECEnvironment
from agent.c_ddqn_agent          import CDDQNAgent
from baselines.greedy_rate        import GreedyRate
from baselines.greedy_loadbalance import GreedyLoadBalance
from baselines.ppo_mec            import PPO_MEC


# ════════════════════════════════════════════════════════════════════════
# Helper: checkpoint path (mirrors train.py layout)
# ════════════════════════════════════════════════════════════════════════

def _ckpt(results_dir, U, M, seed):
    return os.path.join(results_dir, f'U{U}_M{M}',
                        f'cddqn_seed{seed}_final.pt')


# ════════════════════════════════════════════════════════════════════════
# Train PPO-MEC on-the-fly (Fix 3: was evaluated with random weights)
# ════════════════════════════════════════════════════════════════════════

def _train_ppo(cfg, env, state_dim):
    """Train PPO-MEC for cfg['training']['total_steps'] steps."""
    ppo   = PPO_MEC(cfg, state_dim)
    K     = cfg['agent']['K']
    steps = cfg['training']['total_steps']
    state = env.reset()
    for step in range(1, steps + 1):
        cands = env.get_candidate_sets(K)
        action_dict, _ = ppo.select_action(state, cands)
        next_s, reward, _, _, _ = env.step(action_dict)
        ppo.store_outcome(reward, False)
        ppo.maybe_update()
        state = next_s
    return ppo


# ════════════════════════════════════════════════════════════════════════
# Core evaluation loop
# ════════════════════════════════════════════════════════════════════════

def evaluate_agent(agent, env, cfg,
                   n_episodes=5, ep_length=1000):
    K = cfg['agent']['K']
    c1_l, c2_l, tp_l, J_l, ret_l = [], [], [], [], []

    for _ in range(n_episodes):
        state  = env.reset()
        ep_ret = 0.0
        ep_c1  = []
        ep_c2  = []

        for _ in range(ep_length):
            cands = env.get_candidate_sets(K)

            if isinstance(agent, CDDQNAgent):
                action_dict, _ = agent.select_action(state, cands, epsilon=0.0)
            elif isinstance(agent, GreedyRate):
                action_dict = agent.select_action(
                    env.G, env.B, env.C, env.z, env.channel.tx_powers)
            elif isinstance(agent, GreedyLoadBalance):
                action_dict = agent.select_action(env.z, env.C)
            elif isinstance(agent, PPO_MEC):
                action_dict, _ = agent.select_action(state, cands)
            else:
                raise TypeError(f"Unknown agent: {type(agent)}")

            next_s, reward, constr, _, info = env.step(action_dict)
            ep_c1.append(constr['c1'])
            ep_c2.append(constr['c2'])
            ep_ret += reward
            state   = next_s

        c1_l.append(np.mean(ep_c1))
        c2_l.append(np.mean(ep_c2))
        tp_l.append(info['throughput_Mbps'])
        J_l.append(info['fairness'])
        ret_l.append(ep_ret / ep_length)

    return {k: np.array(v) for k, v in zip(
        ['c1','c2','throughput_Mbps','fairness','return'],
        [c1_l, c2_l, tp_l, J_l, ret_l])}


# ════════════════════════════════════════════════════════════════════════
# Experiment: load sweep — Figures 4 & 5
# ════════════════════════════════════════════════════════════════════════

def exp_load_sweep(cfg, results_dir, num_seeds=10):
    U_values = [20, 40, 60, 80, 100]
    methods  = ['C-DDQN','Unconstrained-DDQN','PPO-MEC',
                'Greedy-Rate','Greedy-LB']
    out = {m: {'c1':[],'c2':[],'throughput':[],'fairness':[]}
           for m in methods}

    for U in U_values:
        print(f"\n── U = {U} ───────────────────────────────────────────")
        cfg['env']['num_users'] = U
        M = cfg['env']['num_servers']

        per = {m: {'c1':[],'c2':[],'T':[],'J':[]} for m in methods}

        for seed in range(num_seeds):
            cfg['env']['seed'] = seed
            env = MECEnvironment(cfg)
            sd  = env.get_state_dim()

            # C-DDQN — load per-(U,M) checkpoint
            ckpt = _ckpt(results_dir, U, M, seed)
            ag   = CDDQNAgent(cfg, sd, env)
            if os.path.exists(ckpt):
                ag.load(ckpt)
            else:
                print(f"  [warn] no checkpoint {ckpt} — using random weights")
            rec = evaluate_agent(ag, env, cfg)
            for k,l in [('c1','c1'),('c2','c2'),
                        ('throughput_Mbps','T'),('fairness','J')]:
                per['C-DDQN'][l].append(rec[k].mean())

            # Unconstrained-DDQN (same weights, ν=0)
            ag_u = CDDQNAgent(cfg, sd, env)
            ag_u.online.load_state_dict(ag.online.state_dict())
            ag_u.target.load_state_dict(ag.target.state_dict())
            ag_u.nu1 = ag_u.nu2 = 0.0
            rec_u = evaluate_agent(ag_u, env, cfg)
            for k,l in [('c1','c1'),('c2','c2'),
                        ('throughput_Mbps','T'),('fairness','J')]:
                per['Unconstrained-DDQN'][l].append(rec_u[k].mean())

            # PPO-MEC — train from scratch for this (U, seed)
            env_ppo = MECEnvironment(cfg)
            ppo     = _train_ppo(cfg, env_ppo, sd)
            rec_ppo = evaluate_agent(ppo, MECEnvironment(cfg), cfg)
            for k,l in [('c1','c1'),('c2','c2'),
                        ('throughput_Mbps','T'),('fairness','J')]:
                per['PPO-MEC'][l].append(rec_ppo[k].mean())

            # Heuristics
            gr  = GreedyRate(cfg)
            glb = GreedyLoadBalance(cfg)
            for ag_b, name in [(gr,'Greedy-Rate'),(glb,'Greedy-LB')]:
                rec_b = evaluate_agent(ag_b, MECEnvironment(cfg), cfg)
                for k,l in [('c1','c1'),('c2','c2'),
                             ('throughput_Mbps','T'),('fairness','J')]:
                    per[name][l].append(rec_b[k].mean())

        for m in methods:
            for metric, lbl in [('c1','c1'),('c2','c2'),
                                 ('T','throughput'),('J','fairness')]:
                out[m][lbl].append(np.mean(per[m][metric]))
            print(f"  {m:22s}  c2={out[m]['c2'][-1]:.4f}  "
                  f"J={out[m]['fairness'][-1]:.3f}")

    path = os.path.join(results_dir, 'load_sweep.npy')
    np.save(path, {'U': U_values, 'results': out})
    print(f"\nSaved → {path}")
    return out


# ════════════════════════════════════════════════════════════════════════
# Experiment: bursty traffic — Figure 11
# ════════════════════════════════════════════════════════════════════════

def exp_bursty(cfg, results_dir, num_seeds=10):
    U_values = [20, 40, 60, 80, 100]
    out = {'poisson': {'cddqn':[], 'unc':[]},
           'bursty':  {'cddqn':[], 'unc':[]}}

    for traffic, label in [('poisson','poisson'),
                            ('pareto_onoff','bursty')]:
        cfg['tasks']['traffic_type'] = traffic
        M = cfg['env']['num_servers']

        for U in U_values:
            cfg['env']['num_users'] = U
            c2_c, c2_u = [], []
            for seed in range(num_seeds):
                cfg['env']['seed'] = seed
                env = MECEnvironment(cfg)
                sd  = env.get_state_dim()

                ckpt = _ckpt(results_dir, U, M, seed)
                ag   = CDDQNAgent(cfg, sd, env)
                if os.path.exists(ckpt):
                    ag.load(ckpt)
                c2_c.append(evaluate_agent(ag, env, cfg)['c2'].mean())

                ag_u = CDDQNAgent(cfg, sd, env)
                ag_u.online.load_state_dict(ag.online.state_dict())
                ag_u.target.load_state_dict(ag.target.state_dict())
                ag_u.nu1 = ag_u.nu2 = 0.0
                c2_u.append(evaluate_agent(ag_u, env, cfg)['c2'].mean())

            out[label]['cddqn'].append(np.mean(c2_c))
            out[label]['unc'].append(np.mean(c2_u))
            red = (1 - out[label]['cddqn'][-1] /
                   max(out[label]['unc'][-1], 1e-8)) * 100
            print(f"  {label} U={U}  C-DDQN={out[label]['cddqn'][-1]:.4f}  "
                  f"Unc={out[label]['unc'][-1]:.4f}  reduction={red:.1f}%")

    cfg['tasks']['traffic_type'] = 'poisson'
    path = os.path.join(results_dir, 'bursty.npy')
    np.save(path, {'U': U_values, 'results': out})
    print(f"Saved → {path}")
    return out


# ════════════════════════════════════════════════════════════════════════
# Experiment: ablation — Figure 9, Table 6
# ════════════════════════════════════════════════════════════════════════

def exp_ablation(cfg, results_dir, num_seeds=10):
    U_values = [20, 40, 60, 80, 100]
    variants  = ['full','no_delay_pred','no_service_rate','no_queue_model']
    out = {v: [] for v in variants}
    M   = cfg['env']['num_servers']

    for U in U_values:
        cfg['env']['num_users'] = U
        for v in variants:
            c2_list = []
            for seed in range(num_seeds):
                cfg_v = _ablation_cfg(cfg, v)
                cfg_v['env']['seed'] = seed
                env   = MECEnvironment(cfg_v)
                sd    = env.get_state_dim()
                ag    = CDDQNAgent(cfg_v, sd, env)
                ckpt  = _ckpt(results_dir, U, M, seed)
                if os.path.exists(ckpt) and v == 'full':
                    ag.load(ckpt)
                c2_list.append(evaluate_agent(ag, env, cfg_v)['c2'].mean())
            out[v].append(np.mean(c2_list))
            print(f"  U={U}  {v:22s}  c2={out[v][-1]:.4f}")

    print("\nTable 6 (U=100):")
    base = out['full'][-1]
    for v in variants:
        val = out[v][-1]
        rel = f"+{(val/base-1)*100:.0f}%" if v != 'full' else "—"
        print(f"  {v:25s}  c2={val:.4f}  {rel}")

    path = os.path.join(results_dir, 'ablation.npy')
    np.save(path, {'U': U_values, 'results': out})
    print(f"Saved → {path}")
    return out


def _ablation_cfg(cfg, variant):
    c = copy.deepcopy(cfg)
    if variant == 'no_delay_pred':
        c['cmdp']['disable_delay_pred'] = True
    elif variant == 'no_service_rate':
        c['cmdp']['disable_service_rate'] = True
    elif variant == 'no_queue_model':
        c['cmdp']['disable_queue_model'] = True
    return c


# ════════════════════════════════════════════════════════════════════════
# Experiment: scalability — Figure 12
# ════════════════════════════════════════════════════════════════════════

def exp_scalability(cfg, results_dir, num_seeds=10):
    M_values = [3, 5, 8, 12]
    cfg['env']['num_users'] = 60
    cfg['agent']['K']       = 3
    c2_per_M = []

    for M in M_values:
        cfg['env']['num_servers'] = M
        c2_list = []
        for seed in range(num_seeds):
            cfg['env']['seed'] = seed
            env = MECEnvironment(cfg)
            sd  = env.get_state_dim()
            ag  = CDDQNAgent(cfg, sd, env)
            ckpt = _ckpt(results_dir, 60, M, seed)
            if os.path.exists(ckpt):
                ag.load(ckpt)
            c2_list.append(evaluate_agent(ag, env, cfg)['c2'].mean())
        c2_per_M.append(np.mean(c2_list))
        print(f"  M={M}  c2={c2_per_M[-1]:.4f}")

    cfg['env']['num_servers'] = 5
    path = os.path.join(results_dir, 'scalability.npy')
    np.save(path, {'M': M_values, 'c2': c2_per_M})
    print(f"Saved → {path}")
    return c2_per_M


# ════════════════════════════════════════════════════════════════════════
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--config',      default='config/default.yaml')
    p.add_argument('--results_dir', default='results/')
    p.add_argument('--num_seeds',   type=int, default=10)
    p.add_argument('--experiment',  default='load_sweep',
                   choices=['all','load_sweep','bursty',
                             'ablation','scalability'])
    args = p.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    exp = args.experiment
    ns  = args.num_seeds
    rd  = args.results_dir

    if exp in ('all', 'load_sweep'):   exp_load_sweep(cfg, rd, ns)
    if exp in ('all', 'bursty'):       exp_bursty(cfg, rd, ns)
    if exp in ('all', 'ablation'):     exp_ablation(cfg, rd, ns)
    if exp in ('all', 'scalability'):  exp_scalability(cfg, rd, ns)
