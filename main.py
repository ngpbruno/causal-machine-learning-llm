"""Run the whole pipeline in order:

    uv run main.py --profile quick   # CPU
    uv run main.py --profile full    # GPU

Every step saves its results under data/<profile>/, so a step can also be run
on its own
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = [
    "scripts/01_sample_logs.py",
    "scripts/02_static_sweep.py",
    "scripts/03_closed_loop.py",
    "scripts/04_figures.py",
]


def main():
    for step in STEPS:
        print(f"\n=== {step} ===", flush=True)
        subprocess.run([sys.executable, str(ROOT / step), *sys.argv[1:]], check=True)


if __name__ == "__main__":
    main()
