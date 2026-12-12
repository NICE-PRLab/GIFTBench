"""Command-line helpers for inspecting a ForenScope checkout."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict

from .config import ExperimentConfig
from .strategies import REGISTRY


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="forenscope")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("list-strategies", help="list registered model strategies")
    config_parser = subparsers.add_parser("show-config", help="validate and print a YAML config")
    config_parser.add_argument("config")
    args = parser.parse_args(argv)
    if args.command == "list-strategies":
        for spec in REGISTRY.specs():
            suffix = " [inference-only]" if spec.inference_only else ""
            print(f"{spec.name}: {spec.description}{suffix}")
        return 0
    if args.command == "show-config":
        print(json.dumps(asdict(ExperimentConfig.from_yaml(args.config)), indent=2, default=str))
        return 0
    return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
