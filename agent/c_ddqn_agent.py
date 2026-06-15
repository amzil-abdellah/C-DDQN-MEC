"""
C-DDQN Agent — Algorithm 1 of the paper.

Implements:
  • Double DQN target (Equation 31)          — mitigates overestimation bias
  • Lagrangian augmented reward (Equation 30) — r̃ = r − ν₁c₁ − ν₂c₂
  • Dual variable update (Equation 33)        — νₖ ← [νₖ + η(cₖ − Γₖ)]⁺
  • Top-K candidate-set factorisation         — per-user independent action
  • ε-greedy exploration with linear decay
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from agent.networks     import QNetwork
from agent.replay_buffer import ReplayBuffer


class CDDQNAgent:
    """Constrained Double Deep Q-Network agent."""

    # ────────────────────────────────────────────────────────────────────
    def __init__(self, cfg: dict, state_dim: int, env):
        ag   = cfg['agent']
        cmdp = cfg['cmdp']

        self.U     = cfg['env']['num_users']
        self.M     = cfg['env']['num_servers']
        self.K     = ag['K']                        # top-K candidates
        self.L     = ag['L']                        # bandwidth levels
        self.bw_levels = np.array(ag['bw_levels'])  # fractions of W_max

        # Per-user action space: K servers × L bandwidth levels
        self.per_user_action_dim = self.K * self.L
        # Flat joint action index encodes independent per-user choices
        # (factorised — not combinatorial)
        self.action_dim = self.per_user_action_dim  # per-user; decoded per user

        # Device
        self.device = torch.device(
            'cuda' if torch.cuda.is_available() else 'cpu')

        # Networks (Table 5: [128, 128] ReLU)
        hidden = ag.get('hidden_sizes', [128, 128])
        self.online = QNetwork(state_dim, self.action_dim, hidden).to(self.device)
        self.target = QNetwork(state_dim, self.action_dim, hidden).to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()

        # Optimiser (Table 5: Adam, lr = 10⁻⁴)
        self.optimizer = optim.Adam(self.online.parameters(), lr=ag['lr'])

        # Replay buffer (Table 5: 10^5)
        self.buffer = ReplayBuffer(ag['buffer_size'])

        # Training hyper-parameters
        self.gamma       = ag['gamma']
        self.batch_size  = ag['batch_size']
        self.C_upd       = ag['target_update_period']

        # ε-greedy exploration
        self.eps       = ag['eps_start']
        self.eps_end   = ag['eps_end']
        self.eps_decay = (ag['eps_start'] - ag['eps_end']) / ag['eps_decay_steps']

        # Lagrangian dual variables (Equation 33)
        self.eta    = cmdp['eta']        # dual step size η
        self.gamma1 = cmdp['gamma1']     # Γ₁ (capacity)
        self.gamma2 = cmdp['gamma2']     # Γ₂ (delay)
        self.nu1    = 0.0               # ν₁
        self.nu2    = 0.0               # ν₂

        # Server bandwidth max (for action decoding)
        self.W_max = cfg['server']['W_max_MHz'] * 1e6    # [Hz]

        # Step counter
        self._steps = 0

        self._env = env   # reference needed for candidate sets

    # ════════════════════════════════════════════════════════════════════
    # Action selection
    # ════════════════════════════════════════════════════════════════════

    def select_action(self, state: np.ndarray,
                      candidate_sets: list,
                      epsilon: float = None):
        """
        Per-user ε-greedy action selection over the top-K factorised space.

        Parameters
        ----------
        state          : flat normalised state vector (state_dim,)
        candidate_sets : list of U lists, each of K server indices
        epsilon        : override ε (used during evaluation when set to 0)

        Returns
        -------
        action_dict : {'X': (U,M) int, 'W': (U,M) float}
        flat_actions: list of U per-user action indices (for replay storage)
        """
        eps = self.eps if epsilon is None else epsilon

        s = torch.FloatTensor(state).unsqueeze(0).to(self.device)

        with torch.no_grad():
            q_vals = self.online(s).squeeze(0).cpu().numpy()  # (per_user_action_dim,)

        flat_actions = []
        for u in range(self.U):
            if np.random.rand() < eps:
                flat_actions.append(
                    np.random.randint(self.per_user_action_dim))
            else:
                flat_actions.append(int(np.argmax(q_vals)))

        action_dict = self._decode_actions(flat_actions, candidate_sets)
        return action_dict, flat_actions

    # ────────────────────────────────────────────────────────────────────
    def _decode_actions(self, flat_actions: list,
                        candidate_sets: list) -> dict:
        """
        Decode per-user flat indices into (U,M) assignment matrices.

            server_choice = a_u // L  →  index into candidate_sets[u]
            bw_choice     = a_u  % L  →  index into bw_levels
        """
        X = np.zeros((self.U, self.M), dtype=int)
        W = np.zeros((self.U, self.M))

        for u in range(self.U):
            a_u           = flat_actions[u]
            server_choice = a_u // self.L
            bw_choice     = a_u  % self.L

            cands     = candidate_sets[u]
            j         = cands[min(server_choice, len(cands) - 1)]
            X[u, j]   = 1
            W[u, j]   = self.bw_levels[bw_choice] * self.W_max

        return {'X': X, 'W': W}

    # ════════════════════════════════════════════════════════════════════
    # Lagrangian dual update (Equation 33)
    # ════════════════════════════════════════════════════════════════════

    def update_dual(self, c1: float, c2: float):
        """
        νₖ ← [νₖ + η (cₖ(t) − Γₖ)]⁺    k ∈ {1, 2}   (Equation 33)
        """
        self.nu1 = max(0.0, self.nu1 + self.eta * (c1 - self.gamma1))
        self.nu2 = max(0.0, self.nu2 + self.eta * (c2 - self.gamma2))

    # ────────────────────────────────────────────────────────────────────
    def augmented_reward(self, r: float, c1: float, c2: float) -> float:
        """r̃(t) = r(t) − ν₁ c₁(t) − ν₂ c₂(t)  (Equation 30)."""
        return r - self.nu1 * c1 - self.nu2 * c2

    # ════════════════════════════════════════════════════════════════════
    # Learning update (Equations 31, 32 — Double DQN)
    # ════════════════════════════════════════════════════════════════════

    def learn(self):
        """
        Sample a mini-batch and update Q-network parameters.

        Returns
        -------
        loss : float  (mean-squared Bellman error, Equation 32)
                      or None if buffer is not yet large enough
        """
        if len(self.buffer) < self.batch_size:
            return None

        states, actions, rewards, next_states, dones = \
            self.buffer.sample(self.batch_size)

        s  = torch.FloatTensor(states).to(self.device)
        a  = torch.LongTensor(actions).to(self.device)
        r  = torch.FloatTensor(rewards).to(self.device)
        s_ = torch.FloatTensor(next_states).to(self.device)
        d  = torch.FloatTensor(dones).to(self.device)

        # ── Double DQN target (Equation 31) ──────────────────────────────
        with torch.no_grad():
            # Action selected by online network
            a_next = self.online(s_).argmax(1)
            # Evaluated by target network
            q_next = self.target(s_).gather(1, a_next.unsqueeze(1)).squeeze(1)
            y = r + self.gamma * q_next * (1.0 - d)

        # ── Current Q-values (Equation 32) ───────────────────────────────
        q_curr = self.online(s).gather(1, a.unsqueeze(1)).squeeze(1)

        loss = nn.MSELoss()(q_curr, y)

        self.optimizer.zero_grad()
        loss.backward()
        # Gradient clipping for stability
        nn.utils.clip_grad_norm_(self.online.parameters(), max_norm=10.0)
        self.optimizer.step()

        # ── Target network update ─────────────────────────────────────────
        self._steps += 1
        if self._steps % self.C_upd == 0:
            self.target.load_state_dict(self.online.state_dict())

        # ── ε decay ──────────────────────────────────────────────────────
        self.eps = max(self.eps_end, self.eps - self.eps_decay)

        return loss.item()

    # ════════════════════════════════════════════════════════════════════
    # Persistence
    # ════════════════════════════════════════════════════════════════════

    def save(self, path: str):
        torch.save({
            'online':  self.online.state_dict(),
            'target':  self.target.state_dict(),
            'nu1':     self.nu1,
            'nu2':     self.nu2,
            'eps':     self.eps,
            'steps':   self._steps,
        }, path)
        print(f"[C-DDQN] Checkpoint saved → {path}")

    def load(self, path: str):
        ckpt = torch.load(path, map_location=self.device)
        self.online.load_state_dict(ckpt['online'])
        self.target.load_state_dict(ckpt['target'])
        self.nu1    = ckpt.get('nu1', 0.0)
        self.nu2    = ckpt.get('nu2', 0.0)
        self.eps    = ckpt.get('eps', self.eps_end)
        self._steps = ckpt.get('steps', 0)
        self.target.eval()
        print(f"[C-DDQN] Checkpoint loaded ← {path}")
