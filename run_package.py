"""Operator-facing entry point for the package."""
from __future__ import annotations

import argparse
import runpy
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

MODULE_MAP = {
    'doctor': 'package_doctor',
    'exact': 'benchmark_exact',
    'validate': 'estimator_validation',
    'compress': 'alphabet_compression',
    'ratchet': 'ratchet_exact',
    'design': 'observer_design',
}


def run_module(name: str) -> None:
    print(f'\n=== Running {name} ===\n')
    runpy.run_module(MODULE_MAP[name], run_name='__main__')


def main() -> None:
    parser = argparse.ArgumentParser(description='Run the partial-information irreversibility toolkit')
    parser.add_argument('command', choices=['doctor', 'exact', 'validate', 'compress', 'ratchet', 'design', 'all'])
    args = parser.parse_args()

    if args.command == 'all':
        for cmd in ['doctor', 'exact', 'compress', 'ratchet', 'design', 'validate']:
            run_module(cmd)
    else:
        run_module(args.command)


if __name__ == '__main__':
    main()
