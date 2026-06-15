"""
baselines/ppo_mec.py
PPO-MEC: Proximal Policy Optimisation for discrete MEC offloading.
No Lagrangian constraint mechanism (ν₁ = ν₂ = 0).
Reference: Schulman et al., arXiv:1707.06347.
Same [128,128] ReLU architecture as C-DDQN for fair comparison (Table 4).
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical


# ════════════════════════════════════════════════════════════════════════
class _Actor(nn.Module):
    def __init__(self, state_dim, per_user_action_dim, num_users,
                 hidden=(128, 128)):
        super().__init__()
        self.U = num_users
        self.A = per_user_action_dim
        layers = []
        prev = state_dim
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU()]
            prev = h
        layers.append(nn.Linear(prev, num_users * per_user_action_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, s):
        return self.net(s).view(-1, self.U, self.A)   # (B, U, A)

    def get_dist(self, s):
        return Categorical(logits=self.forward(s))     # independent per user


class _Critic(nn.Module):
    def __init__(self, state_dim, hidden=(128, 128)):
        super().__init__()
        layers = []
        prev = state_dim
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU()]
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, s):
        return self.net(s).squeeze(-1)


# ════════════════════════════════════════════════════════════════════════
class PPO_MEC:
    """PPO-MEC baseline — no constraint enforcement."""

    def __init__(self, cfg: dict, state_dim: int):
        ag  = cfg['agent']
        ppo = cfg['ppo']
        env = cfg['env']
        srv = cfg['server']

        self.U    = env['num_users']
        self.M    = env['num_servers']
        self.K    = ag['K']
        self.L    = ag['L']
        self.per_user_action_dim = self.K * self.L
        self.bw_levels = np.array(ag['bw_levels']) * srv['W_max_MHz'] * 1e6

        self.gamma    = ag['gamma']
        self.eps_clip = ppo['eps_clip']
        self.k_epochs = ppo['k_epochs']
        self.update_every = ppo['update_every']

        self.device = torch.device(
            'cuda' if torch.cuda.is_available() else 'cpu')

        self.actor  = _Actor(state_dim, self.per_user_action_dim,
                             self.U).to(self.device)
        self.critic = _Critic(state_dim).to(self.device)

        self.actor_opt  = optim.Adam(self.actor.parameters(),  lr=ppo['lr'])
        self.critic_opt = optim.Adam(self.critic.parameters(), lr=ppo['lr'])

        # Trajectory buffers
        self._states:    list = []
        self._actions:   list = []
        self._log_probs: list = []
        self._rewards:   list = []
        self._dones:     list = []
        self._values:    list = []
        self._step = 0

    # ────────────────────────────────────────────────────────────────────
    def select_action(self, state: np.ndarray,
                      candidate_sets: list) -> tuple:
        """
        Returns
        -------
        action_dict : {'X': (U,M), 'W': (U,M)}
        flat_actions: (U,) per-user action indices
        """
        s = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits = self.actor(s)          # (1, U, A)
            value  = self.critic(s).item()

        flat_actions = []
        log_prob_sum = 0.0
        for u in range(self.U):
            dist = Categorical(logits=logits[0, u])
            a    = dist.sample()
            flat_actions.append(a.item())
            log_prob_sum += dist.log_prob(a).item()

        self._states.append(state)
        self._actions.append(flat_actions)
        self._log_probs.append(log_prob_sum)
        self._values.append(value)

        return self._decode(flat_actions, candidate_sets), flat_actions

    # ────────────────────────────────────────────────────────────────────
    def store_outcome(self, reward: float, done: bool):
        self._rewards.append(reward)
        self._dones.append(done)
        self._step += 1

    # ────────────────────────────────────────────────────────────────────
    def maybe_update(self):
        """Update after every `update_every` steps."""
        if self._step % self.update_every == 0 and len(self._rewards) > 0:
            return self._update()
        return None, None

    # ────────────────────────────────────────────────────────────────────
    def _decode(self, flat_actions, candidate_sets):
        X = np.zeros((self.U, self.M), dtype=int)
        W = np.zeros((self.U, self.M))
        for u in range(self.U):
            a = flat_actions[u]
            j = candidate_sets[u][min(a // self.L, len(candidate_sets[u]) - 1)]
            X[u, j] = 1
            W[u, j] = self.bw_levels[a % self.L]
        return {'X': X, 'W': W}

    # ────────────────────────────────────────────────────────────────────
    def _update(self):
        # Compute discounted returns
        returns = []
        G = 0.0
        for r, done in zip(reversed(self._rewards), reversed(self._dones)):
            if done:
                G = 0.0
            G = r + self.gamma * G
            returns.insert(0, G)

        s_t  = torch.FloatTensor(np.array(self._states)).to(self.device)
        a_t  = torch.LongTensor(np.array(self._actions)).to(self.device)  # (T, U)
        old_lp = torch.FloatTensor(self._log_probs).to(self.device).detach()
        ret_t  = torch.FloatTensor(returns).to(self.device)
        adv    = ret_t - torch.FloatTensor(self._values).to(self.device)
        adv    = (adv - adv.mean()) / (adv.std() + 1e-8)

        a_loss_avg = c_loss_avg = 0.0
        for _ in range(self.k_epochs):
            logits = self.actor(s_t)                         # (T, U, A)
            lp_new = torch.zeros(s_t.shape[0], device=self.device)
            for u in range(self.U):
                dist    = Categorical(logits=logits[:, u, :])
                lp_new += dist.log_prob(a_t[:, u])

            ratio = torch.exp(lp_new - old_lp)
            s1    = ratio * adv
            s2    = torch.clamp(ratio, 1 - self.eps_clip, 1 + self.eps_clip) * adv
            a_loss = -torch.min(s1, s2).mean()
            c_loss = nn.MSELoss()(self.critic(s_t), ret_t)

            self.actor_opt.zero_grad()
            self.critic_opt.zero_grad()
            (a_loss + 0.5 * c_loss).backward()
            nn.utils.clip_grad_norm_(self.actor.parameters(),  0.5)
            nn.utils.clip_grad_norm_(self.critic.parameters(), 0.5)
            self.actor_opt.step()
            self.critic_opt.step()
            a_loss_avg += a_loss.item()
            c_loss_avg += c_loss.item()

        self._states    = []
        self._actions   = []
        self._log_probs = []
        self._rewards   = []
        self._dones     = []
        self._values    = []

        return a_loss_avg / self.k_epochs, c_loss_avg / self.k_epochs
