from __future__ import annotations

import argparse
from pathlib import Path


def parse_runner_args(description: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--force-retrain",
        action="store_true",
        help="Retrain each seed even if checkpoints already exist.",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="Optional subset of seeds to run. Defaults to the config seeds.",
    )
    return parser.parse_args()


def resolve_selected_seeds(config_seeds, requested_seeds):
    if requested_seeds is None:
        return list(config_seeds)

    configured = list(config_seeds)
    unknown_seeds = [seed for seed in requested_seeds if seed not in configured]
    if unknown_seeds:
        raise ValueError(f"Unknown seeds requested: {unknown_seeds}. Available seeds: {configured}")
    return list(requested_seeds)


def list_checkpoints(seed_ckpt_path: Path):
    return sorted(seed_ckpt_path.glob("*.ckpt"), key=lambda path: path.stat().st_mtime, reverse=True)
