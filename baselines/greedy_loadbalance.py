"""
baselines/greedy_loadbalance.py
Greedy-LoadBalance: assign users to the server with the lowest current vCPU load.
Reference: Xu et al., IEEE Internet of Things Journal, 2021.
"""

import numpy as np


class GreedyLoadBalance:
    """Load-balancing greedy allocation — no learning, capacity-aware only."""

    def __init__(self, cfg: dict):
        srv = cfg['server']
        self.U     = cfg['env']['num_users']
        self.M     = cfg['env']['num_servers']
        self.W_max = srv['W_max_MHz'] * 1e6

    # ────────────────────────────────────────────────────────────────────
    def select_action(self, vcpu_demand, server_capacities):
        """
        Parameters
        ----------
        vcpu_demand      : (U,) z_u [vCPUs]
        server_capacities: (M,) C_j [vCPUs]

        Returns
        -------
        dict: {'X': (U,M), 'W': (U,M)}
        """
        X   = np.zeros((self.U, self.M), dtype=int)
        load = np.zeros(self.M)

        for u in np.argsort(vcpu_demand)[::-1]:
            rem      = server_capacities - load
            feasible = np.where(rem >= vcpu_demand[u])[0]
            if len(feasible) > 0:
                j = feasible[np.argmin(load[feasible])]
                X[u, j] = 1
                load[j] += vcpu_demand[u]

        W = self._alloc_bw_equal(X)
        return {'X': X, 'W': W}

    def _alloc_bw_equal(self, X):
        W = np.zeros((self.U, self.M))
        for j in range(self.M):
            uj = np.where(X[:, j] == 1)[0]
            if len(uj) > 0:
                share = self.W_max / len(uj)
                for u in uj:
                    W[u, j] = share
        return W
