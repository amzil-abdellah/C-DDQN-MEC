"""
scripts/plot_results.py
Reproduce Figures 3–12 from saved .npy result files.

Usage
-----
    python scripts/plot_results.py --results_dir results/
"""

import argparse
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

# ── Shared style ─────────────────────────────────────────────────────────────
plt.rcParams.update({
    'font.family':    'DejaVu Serif',
    'font.size':      11,
    'axes.labelsize': 12,
    'axes.titlesize': 12,
    'legend.fontsize': 9.5,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'lines.linewidth': 1.8,
    'lines.markersize': 7,
})

COLORS = {
    'C-DDQN':              '#1a6faf',
    'Unconstrained-DDQN':  '#d94f3d',
    'PPO-MEC':             '#e8960a',
    'Greedy-LB':           '#4daf4a',
    'Greedy-Rate':         '#984ea3',
}
MARKERS = {
    'C-DDQN':              'v',
    'Unconstrained-DDQN':  's',
    'PPO-MEC':             'D',
    'Greedy-LB':           '^',
    'Greedy-Rate':         'o',
}


def _ax_style(ax, xlabel, ylabel, panel=None):
    ax.set_xlabel(xlabel, labelpad=4)
    ax.set_ylabel(ylabel, labelpad=4)
    ax.grid(True, ls='--', lw=0.45, alpha=0.55)
    ax.tick_params(which='both', direction='in', top=True, right=True)
    if panel:
        ax.text(0.04, 0.96, panel, transform=ax.transAxes,
                fontsize=12, fontweight='bold', va='top', ha='left')


# ════════════════════════════════════════════════════════════════════════
def plot_figure3(log_dir, out_dir):
    """Figure 3 — Learning convergence (moving average episode return)."""
    fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)

    for seed in range(10):
        path = os.path.join(log_dir, f'log_seed{seed}.npy')
        if not os.path.exists(path):
            continue
        log = np.load(path, allow_pickle=True).item()
        ret = np.array(log['returns'])
        ax.plot(np.arange(len(ret)), ret, alpha=0.15,
                color=COLORS['C-DDQN'], lw=1)

    # Aggregate mean ± std
    all_ret = []
    for seed in range(10):
        path = os.path.join(log_dir, f'log_seed{seed}.npy')
        if os.path.exists(path):
            log = np.load(path, allow_pickle=True).item()
            all_ret.append(log['returns'])

    if all_ret:
        min_len = min(len(r) for r in all_ret)
        arr     = np.array([r[:min_len] for r in all_ret])
        x       = np.arange(min_len)
        mu, sd  = arr.mean(0), arr.std(0)
        ax.fill_between(x, mu - sd, mu + sd,
                        color=COLORS['C-DDQN'], alpha=0.2)
        ax.plot(x, mu, color=COLORS['C-DDQN'], label='C-DDQN')

    _ax_style(ax, 'Training Episodes', 'Moving Avg. Episode Return')
    ax.legend()
    fig.savefig(os.path.join(out_dir, 'fig3_convergence.pdf'),
                dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved fig3_convergence.pdf")


# ════════════════════════════════════════════════════════════════════════
def plot_figure4(data, out_dir):
    """Figure 4 — Capacity and delay violation vs U."""
    U     = data['U']
    res   = data['results']
    mlist = ['C-DDQN', 'Unconstrained-DDQN', 'PPO-MEC', 'Greedy-LB', 'Greedy-Rate']

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), constrained_layout=True)
    for ax_idx, (ax, key, panel, ylabel) in enumerate(zip(
        axes,
        ['c1', 'c2'],
        ['(a)', '(b)'],
        [r'$P_{\mathrm{viol\text{-}c}}$', r'$P_{\mathrm{viol\text{-}d}}$'],
    )):
        for m in mlist:
            vals = np.array(res[m][key])
            ax.plot(U, vals, color=COLORS[m], marker=MARKERS[m], label=m)
        ax.set_xlim(15, 105)
        ax.set_ylim(-0.02, 0.82)
        ax.set_xticks(U)
        ax.yaxis.set_major_locator(ticker.MultipleLocator(0.2))
        _ax_style(ax, 'Number of Users $U$', ylabel, panel)
        if ax_idx == 0:
            ax.legend(loc='upper left', fontsize=8.5,
                      framealpha=0.9, edgecolor='#ccc')

    fig.savefig(os.path.join(out_dir, 'fig4_violations.pdf'),
                dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved fig4_violations.pdf")


# ════════════════════════════════════════════════════════════════════════
def plot_figure9_table6(data, out_dir):
    """Figure 9 + Table 6 — Ablation study."""
    U      = data['U']
    res    = data['results']
    labels = {
        'full':           'Full C-DDQN',
        'no_delay_pred':  'w/o Delay Pred.',
        'no_service_rate':'w/o Service-Rate',
        'no_queue_model': 'w/o Queue Model',
    }
    colors = ['#1a6faf', '#e8960a', '#d94f3d', '#4daf4a']
    markers= ['v', 'D', 's', '^']

    fig, ax = plt.subplots(figsize=(6, 4.2), constrained_layout=True)
    for (k, lbl), c, mk in zip(labels.items(), colors, markers):
        ax.plot(U, res[k], color=c, marker=mk, label=lbl)
    _ax_style(ax, 'Number of Users $U$', r'Delay Violation Rate $c_2$')
    ax.legend(fontsize=9)
    fig.savefig(os.path.join(out_dir, 'fig9_ablation.pdf'),
                dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved fig9_ablation.pdf")

    # Table 6
    print("\nTable 6 — Ablation at U = 100:")
    print(f"  {'Variant':<30} {'c2':>8}  {'Δ':>8}")
    base = res['full'][-1]
    for k, lbl in labels.items():
        v   = res[k][-1]
        rel = f"+{(v/base-1)*100:.0f}%" if k != 'full' else "—"
        print(f"  {lbl:<30} {v:8.4f}  {rel:>8}")


# ════════════════════════════════════════════════════════════════════════
def plot_figure11(data, out_dir):
    """Figure 11 — Bursty traffic robustness."""
    U = data['U']
    res = data['results']

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), constrained_layout=True)
    for ax, traffic, panel, title in zip(
        axes,
        ['poisson', 'bursty'],
        ['(a)', '(b)'],
        ['Poisson traffic', 'Bursty Pareto ON/OFF traffic'],
    ):
        for m, lbl in [('cddqn', 'C-DDQN'), ('unc', 'Unconstrained-DDQN')]:
            ax.plot(U, res[traffic][m],
                    color=COLORS[lbl], marker=MARKERS[lbl], label=lbl)
        ax.set_xlim(15, 105)
        ax.set_ylim(-0.02, 0.65)
        ax.set_xticks(U)
        _ax_style(ax, 'Number of Users $U$',
                  r'Delay Violation Rate $c_2$', panel)
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=9)

        # Inset reduction percentage at U=100
        c_c  = res[traffic]['cddqn'][-1]
        c_u  = res[traffic]['unc'][-1]
        red  = (1 - c_c / max(c_u, 1e-8)) * 100
        ax.text(0.62, 0.12, f'C-DDQN: {red:.0f}%\nvs. Unconstrained',
                transform=ax.transAxes, fontsize=8.5,
                bbox=dict(fc='white', ec='#aaa', boxstyle='round,pad=0.3'))

    fig.savefig(os.path.join(out_dir, 'fig11_bursty.pdf'),
                dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved fig11_bursty.pdf")


# ════════════════════════════════════════════════════════════════════════
def plot_figure12(data, out_dir):
    """Figure 12 — Scalability vs M."""
    M  = data['M']
    c2 = data['c2']

    fig, ax = plt.subplots(figsize=(5.5, 4), constrained_layout=True)
    ax.plot(M, c2, color=COLORS['C-DDQN'], marker='v', label='C-DDQN $c_2$')
    _ax_style(ax, 'Number of MEC Servers $M$',
              r'Delay Violation Rate $c_2$', '(a)')
    ax.legend()
    fig.savefig(os.path.join(out_dir, 'fig12_scalability.pdf'),
                dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved fig12_scalability.pdf")


# ════════════════════════════════════════════════════════════════════════
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--results_dir', default='results/')
    p.add_argument('--out_dir',     default='results/figures/')
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    rd = args.results_dir

    plot_figure3(rd, args.out_dir)

    for fname, plot_fn in [
        ('load_sweep.npy',  plot_figure4),
        ('ablation.npy',    plot_figure9_table6),
        ('bursty.npy',      plot_figure11),
        ('scalability.npy', plot_figure12),
    ]:
        path = os.path.join(rd, fname)
        if os.path.exists(path):
            data = np.load(path, allow_pickle=True).item()
            plot_fn(data, args.out_dir)
        else:
            print(f"[skip] {fname} not found — run evaluate.py first")
