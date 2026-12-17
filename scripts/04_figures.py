"""Step 4: figures for the report, from the cached results."""

import pandas as pd

from llm_ope.config import load_config, parse_args
from llm_ope.plots import figure_estimators, figure_loop


def main():
    args = parse_args(__doc__)
    cfg = load_config(args.config, args.profile)
    data, figures = cfg["data_dir"], cfg["figure_dir"]

    fig = figure_estimators(
        pd.read_parquet(data / "static_summary.parquet"),
        pd.read_parquet(data / "static_divergence.parquet"),
        pd.read_parquet(data / "static_ess_by_length.parquet"),
    )
    fig.savefig(figures / "fig1_estimators.pdf")
    fig.savefig(figures / "fig1_estimators.png", dpi=200)

    fig = figure_loop(pd.read_parquet(data / "loop.parquet"))
    fig.savefig(figures / "fig2_loop.pdf")
    fig.savefig(figures / "fig2_loop.png", dpi=200)
    print(f"Figures saved to {figures}")


if __name__ == "__main__":
    main()
