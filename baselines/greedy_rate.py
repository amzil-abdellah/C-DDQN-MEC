"""
baselines/greedy_rate.py
Greedy-Rate: assign each user to the feasible server maximising uplink rate.

"""

import numpy as np


class GreedyRate:
    """Rate-maximising greedy allocation (no learning, no constraint awareness)."""

    def __init__(self, cfg: dict):
        srv = cfg['server']
        ch  = cfg['channel']
        ag  = cfg['agent']

        self.U      = cfg['env']['num_users']
        self.M      = cfg['env']['num_servers']
        self.W_max  = srv['W_max_MHz'] * 1e6
        self.N0     = 10 ** ((ch['noise_psd_dBm_Hz'] - 30) / 10.0)
        self.bw_levels = np.array(ag['bw_levels']) * self.W_max

    # ────────────────────────────────────────────────────────────────────
    def select_action(self, G, task_sizes, server_capacities,
                      vcpu_demand, tx_powers):
        """
        Parameters
        ----------
        G                : (U, M) channel gains
        task_sizes       : (U,)   B_u [bits]
        server_capacities: (M,)   C_j [vCPUs]
        vcpu_demand      : (U,)   z_u [vCPUs]
        tx_powers        : (U,)   P_u [W]

        Returns
        -------
        dict: {'X': (U,M), 'W': (U,M)}
        """
        # Rate proxy: equal bandwidth share for ranking (Equation 5)
        W_proxy = np.full((self.U, self.M), self.W_max / max(self.U, 1))
        R       = self._rates(G, W_proxy, tx_powers)

        X   = np.zeros((self.U, self.M), dtype=int)
        rem = server_capacities.copy()

        for u in np.argsort(task_sizes)[::-1]:           # largest task first
            feasible = np.where(rem >= vcpu_demand[u])[0]
            if len(feasible) > 0:
                j = feasible[np.argmax(R[u, feasible])]
                X[u, j] = 1
                rem[j] -= vcpu_demand[u]

        W = self._alloc_bw(X, task_sizes)
        return {'X': X, 'W': W}

    def _rates(self, G, W, P):
        W_s = np.where(W > 0, W, 1.0)
        R   = W_s * np.log2(1.0 + P[:, None] * G / (self.N0 * W_s))
        return np.where(W > 0, R, 0.0)

    def _alloc_bw(self, X, B):
        W = np.zeros((self.U, self.M))
        for j in range(self.M):
            uj = np.where(X[:, j] == 1)[0]
            if len(uj) == 0:
                continue
            tot = B[uj].sum() + 1e-8
            for u in uj:
                W[u, j] = (B[u] / tot) * self.W_max
        return W
