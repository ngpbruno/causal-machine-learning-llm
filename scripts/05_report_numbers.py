"""Step 5 (optional): print the numbers quoted in the report.

The report is written in LaTeX (Overleaf), so its tables are typed by hand. After
rerunning any step, run this script and copy the new numbers into the report:

    uv run scripts/05_report_numbers.py --profile full
"""

import numpy as np
import pandas as pd

from llm_ope.config import load_config, parse_args

LEVEL = 0.75  # reward level at which the loop's arms are compared
ARMS = {
    "unregulated": "None",
    "reverse-KL": "RLHF (reverse KL)",
    "forward-KL": "Forward KL",
}


def at_reward(loop, level):
    """Each run's values at the round where its reward first reaches `level`.

    Values between rounds are interpolated; ESS on the log scale.
    """
    rows = []
    for (arm, seed), g in loop.groupby(["arm", "seed"]):
        g = g.sort_values("round")
        reward = np.maximum.accumulate(g["true_value"].to_numpy())
        row = {"arm": arm, "seed": seed}
        for col in ["round", "entropy", "kl_reverse", "kl_forward", "dr_error_pi0"]:
            row[col] = np.interp(level, reward, g[col])
        for col in ["ess_pi0", "ess_drift"]:
            row[col] = np.exp(np.interp(level, reward, np.log(g[col])))
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    args = parse_args(__doc__)
    cfg = load_config(args.config, args.profile)
    data = cfg["data_dir"]

    truth = pd.read_parquet(data / "static_truth.parquet").set_index("delta")
    summary = pd.read_parquet(data / "static_summary.parquet")
    divergence = pd.read_parquet(data / "static_divergence.parquet").set_index("delta")
    loop = pd.read_parquet(data / "loop.parquet")

    print("True values (Section 5):")
    print(truth.round(4).to_string(), "\n")

    print("Table 1 rows (LaTeX):")
    for delta, row in divergence.iterrows():
        n_eff = row["ess_frac"] * cfg["n_pool"]
        print(
            f"{delta:.1f} & {row['kl']:.3f} & {row['ess_ceiling_from_kl']:.3f} & "
            f"{row['ess_frac']:.3f} & {n_eff:,.0f} & {row['mean_weight']:.3f} \\\\"
        )

    for stat in ["rmse", "bias", "sd"]:
        print(f"\nEstimator {stat} by delta (Section 5.2):")
        table = summary.pivot(index="estimator", columns="delta", values=stat)
        print(table.round(3).to_string())

    matched = at_reward(loop, LEVEL)
    mean = matched.groupby("arm").mean(numeric_only=True)
    low = matched.groupby("arm").min(numeric_only=True)
    high = matched.groupby("arm").max(numeric_only=True)

    def cell(arm, col, scale):
        return (
            f"{mean.loc[arm, col] * scale:.1f} "
            f"[{low.loc[arm, col] * scale:.1f}, {high.loc[arm, col] * scale:.1f}]"
        )

    print(f"\nTable 3 rows at reward {LEVEL} (LaTeX):")
    for arm, label in ARMS.items():
        print(
            f"{label} & {mean.loc[arm, 'round']:.1f} & "
            f"{mean.loc[arm, 'entropy']:.2f} & "
            f"{cell(arm, 'ess_pi0', 100)} & {cell(arm, 'ess_drift', 100)} & "
            f"{cell(arm, 'dr_error_pi0', 100)} \\\\"
        )
    round0 = loop[loop["round"] == 0]
    entropy_drop = 1 - mean["entropy"].mean() / round0["entropy"].mean()
    mean_kl = mean[["kl_reverse", "kl_forward"]].to_numpy().mean()
    print(
        f"\nRound-0 reward {round0['true_value'].mean():.3f}; "
        f"entropy drop by reward {LEVEL}: {entropy_drop:.1%}; "
        f"mean KL at that point: {mean_kl:.2f}"
    )


if __name__ == "__main__":
    main()
