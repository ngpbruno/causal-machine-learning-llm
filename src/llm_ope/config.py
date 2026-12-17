"""Load settings, pick the device and fix random seeds."""

import argparse
import random
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_config(path=None, profile="quick"):
    """Read config.yaml and merge the chosen size profile into the top level."""
    path = Path(path) if path else ROOT / "config.yaml"
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if profile not in cfg["profiles"]:
        raise ValueError(
            f"Unknown profile {profile!r}; choose from {list(cfg['profiles'])}"
        )
    cfg.update(cfg["profiles"][profile])
    cfg["profile"] = profile
    cfg["data_dir"] = ROOT / cfg["data_dir"] / profile
    cfg["figure_dir"] = ROOT / cfg["figure_dir"] / profile
    cfg["data_dir"].mkdir(parents=True, exist_ok=True)
    cfg["figure_dir"].mkdir(parents=True, exist_ok=True)
    return cfg


def parse_args(description):
    """Command-line options shared by every script."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--profile", default="quick", help="quick or full")
    parser.add_argument("--config", default=None, help="path to a config file")
    return parser.parse_args()


def get_device(setting="auto"):
    if setting == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(setting)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_generator(seed, device):
    """A seeded random generator for sampling on the given device."""
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    return generator
