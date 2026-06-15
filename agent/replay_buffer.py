"""
Experience replay buffer — Table 5: capacity = 10^5 transitions.
Stores the augmented reward r̃(t) computed at collection time.
"""

import numpy as np
from collections import deque
import random


class ReplayBuffer:
    """Uniform experience replay (Section 4.2, Algorithm 1 line 12)."""

    def __init__(self, capacity: int):
        self.capacity = capacity
        self._buf = deque(maxlen=capacity)

    # ────────────────────────────────────────────────────────────────────
    def add(self, state, action, aug_reward, next_state, done):
        """
        Store one transition.

        Parameters
        ----------
        state      : ndarray (state_dim,)
        action     : int        flat action index
        aug_reward : float      r̃(t) = r(t) − ν₁c₁ − ν₂c₂  (Eq. 30)
        next_state : ndarray (state_dim,)
        done       : bool
        """
        self._buf.append((state, action, aug_reward, next_state, done))

    # ────────────────────────────────────────────────────────────────────
    def sample(self, batch_size: int):
        """
        Sample a random mini-batch.

        Returns
        -------
        states, actions, aug_rewards, next_states, dones
        Each is a numpy array with leading batch dimension.
        """
        batch = random.sample(self._buf, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (np.array(states,      dtype=np.float32),
                np.array(actions,     dtype=np.int64),
                np.array(rewards,     dtype=np.float32),
                np.array(next_states, dtype=np.float32),
                np.array(dones,       dtype=np.float32))

    # ────────────────────────────────────────────────────────────────────
    def __len__(self):
        return len(self._buf)
