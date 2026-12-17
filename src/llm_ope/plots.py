"""Figures for the report, saved as vector PDFs.

"""

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

INK, INK_2 = "#191919", "#666666"
GRID, AXIS = "#e7e7e7", "#c2c2c2"
CATEGORICAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
BLUE_RAMP = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]  # light -> dark
MARKERS = ["o", "s", "^", "D", "v", "P"]

ESTIMATORS = ["IPW", "SNIPS", "DM", "DR", "DR-pessimistic", "DR-optimistic"]
# Loop arms: label, colour, marker. Colours follow the categorical order.
ARMS = {
    "unregulated": ("No regulator", CATEGORICAL[1], "o"),
    "reverse-KL": ("Reverse KL (RLHF penalty)", CATEGORICAL[0], "s"),
    "forward-KL": ("Forward KL", CATEGORICAL[2], "^"),
}


def use_report_style():
    mpl.rcParams.update(
        {
            "figure.dpi": 150,
            "font.size": 9,
            "axes.edgecolor": AXIS,
            "axes.labelcolor": INK_2,
            "axes.titlesize": 9,
            "axes.titlecolor": INK,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "legend.frameon": False,
            "legend.fontsize": 8,
            "lines.linewidth": 1.6,
            "lines.markersize": 4.5,
            "pdf.fonttype": 42,
        }
    )


def figure_estimators(summary, divergence, ess_by_length):
    """Figure 1: estimator error against divergence, and ESS against length.

    summary: rows (delta, estimator, rmse); divergence: rows (delta, kl);
    ess_by_length: rows (delta, length, ess_frac).
    """
    use_report_style()
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.0, 3.2), layout="constrained")

    merged = summary.merge(divergence[["delta", "kl"]], on="delta")
    for i, name in enumerate(ESTIMATORS):
        rows = merged[merged["estimator"] == name].sort_values("kl")
        ax_a.plot(
            rows["kl"],
            rows["rmse"],
            color=CATEGORICAL[i],
            marker=MARKERS[i],
            label=name,
        )
    ax_a.set_xscale("log")
    ax_a.set_yscale("log")
    ax_a.set_xlabel("KL(target || logger), nats per response (log scale)")
    ax_a.set_ylabel("RMSE of the value estimate")
    ax_a.set_title("(a) Estimator error against divergence")
    ax_a.legend(ncols=3, loc="upper center", bbox_to_anchor=(0.5, -0.25))

    deltas = sorted(ess_by_length["delta"].unique())
    for colour, delta in zip(BLUE_RAMP[-len(deltas) :], deltas, strict=True):
        rows = ess_by_length[ess_by_length["delta"] == delta].sort_values("length")
        ax_b.plot(
            rows["length"],
            rows["ess_frac"],
            color=colour,
            marker="o",
            label=f"δ = {delta:g}",
        )
    ax_b.set_yscale("log")
    ax_b.set_xlabel("Response length used for the weights (tokens)")
    ax_b.set_ylabel("ESS / n")
    ax_b.set_title("(b) Overlap against response length")
    ax_b.legend(ncols=4, loc="upper center", bbox_to_anchor=(0.5, -0.25))
    return fig


def _geometric_mean(x):
    return float(np.exp(np.mean(np.log(x))))


def figure_loop(loop):
    """Figure 2: the closed loop, one line per arm.

    loop: rows (arm, seed, round, true_value, entropy, ess_pi0, ess_drift).
    Top row: reward and entropy by round (line = mean over seeds, band = range).
    Bottom row: overlap against reward, so arms are compared at equal reward.
    Lines show the geometric mean of ESS over seeds; thin lines show each seed.
    """
    use_report_style()
    agg = (
        loop.groupby(["arm", "round"])
        .agg(
            reward=("true_value", "mean"),
            reward_lo=("true_value", "min"),
            reward_hi=("true_value", "max"),
            entropy=("entropy", "mean"),
            entropy_lo=("entropy", "min"),
            entropy_hi=("entropy", "max"),
            ess_pi0=("ess_pi0", _geometric_mean),
            ess_drift=("ess_drift", _geometric_mean),
        )
        .reset_index()
    )
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.0), layout="constrained")
    (ax_a, ax_b), (ax_c, ax_d) = axes
    by_round = [
        (ax_a, "reward", "Mean reward (true)", "(a) Reward by round"),
        (ax_b, "entropy", "Mean token entropy (nats)", "(b) Output variety by round"),
    ]
    by_reward = [
        (ax_c, "ess_pi0", r"(c) Can $\pi_k$'s logs evaluate $\pi_0$?"),
        (ax_d, "ess_drift", r"(d) Can $\pi_0$'s logs evaluate $\pi_k$?"),
    ]
    for arm, (label, colour, marker) in ARMS.items():
        rows = agg[agg["arm"] == arm].sort_values("round")
        if rows.empty:
            continue
        for ax, column, ylabel, title in by_round:
            ax.fill_between(
                rows["round"],
                rows[f"{column}_lo"],
                rows[f"{column}_hi"],
                color=colour,
                alpha=0.15,
                linewidth=0,
            )
            ax.plot(
                rows["round"], rows[column], color=colour, marker=marker, label=label
            )
            ax.set_xlabel("Fine-tuning round")
            ax.set_ylabel(ylabel)
            ax.set_title(title)
            ax.xaxis.get_major_locator().set_params(integer=True)
        for ax, column, title in by_reward:
            for _, seed_rows in loop[loop["arm"] == arm].groupby("seed"):
                seed_rows = seed_rows.sort_values("round")
                ax.plot(
                    seed_rows["true_value"],
                    seed_rows[column],
                    color=colour,
                    linewidth=0.6,
                    alpha=0.35,
                )
            ax.plot(rows["reward"], rows[column], color=colour, marker=marker)
            ax.set_yscale("log")
            ax.set_xlabel("Mean reward (true)")
            ax.set_ylabel("ESS / n")
            ax.set_title(title)
    fig.legend(*ax_a.get_legend_handles_labels(), loc="outside lower center", ncols=3)
    return fig
