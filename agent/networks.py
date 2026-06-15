"""
Q-Network architecture — Table 5 of the paper.
Two hidden layers of 128 units each with ReLU activations.
Xavier initialisation for stable training.
"""

import torch
import torch.nn as nn


class QNetwork(nn.Module):
    """
    Double DQN Q-network (Section 4.2, Figure 2).

    Architecture  (Table 5):
        state_dim  →  128  →  128  →  action_dim
    All hidden activations: ReLU.
    Output: raw Q-values (no activation).
    """

    def __init__(self, state_dim: int, action_dim: int,
                 hidden_sizes: list = None):
        super().__init__()
        if hidden_sizes is None:
            hidden_sizes = [128, 128]

        self.state_dim  = state_dim
        self.action_dim = action_dim

        layers = []
        prev = state_dim
        for h in hidden_sizes:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU())
            prev = h
        layers.append(nn.Linear(prev, action_dim))
        self.net = nn.Sequential(*layers)

        self._init_weights()

    # ────────────────────────────────────────────────────────────────────
    def _init_weights(self):
        """Xavier / Glorot uniform initialisation."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight,
                                        gain=nn.init.calculate_gain('relu'))
                nn.init.constant_(m.bias, 0.0)

    # ────────────────────────────────────────────────────────────────────
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        state : (batch, state_dim)

        Returns
        -------
        q_values : (batch, action_dim)
        """
        return self.net(state)

    # ────────────────────────────────────────────────────────────────────
    def q_value(self, state: torch.Tensor,
                action: torch.Tensor) -> torch.Tensor:
        """
        Q-value for a specific action.

        Parameters
        ----------
        state  : (batch, state_dim)
        action : (batch,) long

        Returns
        -------
        q : (batch,)
        """
        return self.forward(state).gather(1, action.unsqueeze(1)).squeeze(1)
