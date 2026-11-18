"""Run the remaining validation-only encoder and step-count comparisons."""

import argparse
from pathlib import Path

import yaml

from src.train import train


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    with parser.parse_args().config.open() as config_file:
        base = yaml.safe_load(config_file)
    for encoding in ("rate", "delta"):
        for steps in (5, 10, 20):
            if (encoding, steps) != (base["encoding"], base["steps"]):
                print(f"Validation experiment: {encoding}, T={steps}", flush=True)
                train(dict(base, encoding=encoding, steps=steps))
