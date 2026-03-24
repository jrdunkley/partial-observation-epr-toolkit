"""Fast integrity checks for the toolkit."""
from __future__ import annotations

from pathlib import Path
import importlib
import re
import sys

ROOT = Path(__file__).resolve().parent

CANONICAL_MODULES = [
    'benchmark_exact',
    'estimator_validation',
    'alphabet_compression',
    'ratchet_exact',
    'observer_design',
]

CORE_NOTES = [
    'notes/package_index.txt',
    'notes/theorem_spine.txt',
    'notes/validation_summary.txt',
    'notes/minimal_memory_note.txt',
    'notes/compression_structure.txt',
    'notes/observer_design_notes.txt',
    'README.txt',
    'QUICK_START.txt',
    'requirements.txt',
]

GENERATED_OUTPUTS = [
    'figures/alphabet_compression.pdf',
    'figures/alphabet_compression.png',
    'figures/ratchet_exact.pdf',
    'figures/ratchet_exact.png',
    'figures/estimator_validation.pdf',
    'figures/estimator_validation.png',
    'figures/estimator_validation_variance.pdf',
    'figures/estimator_validation_variance.png',
]

STALE_PATTERNS = [
    r'540 runs',
    r'30 repeats',
    r'6 trajectory lengths',
    r'N\s*=\s*300000',
]


def check(condition: bool, message: str) -> None:
    status = 'PASS' if condition else 'FAIL'
    print(f'[{status}] {message}')
    if not condition:
        raise SystemExit(1)


def main() -> None:
    print('Package doctor')
    print('=' * 72)

    sys.path.insert(0, str(ROOT))

    for name in CANONICAL_MODULES:
        importlib.import_module(name)
        print(f'[PASS] import {name}')

    import benchmark_exact as be
    check(be.run_acceptance_tests(verbose=False), 'benchmark_exact acceptance tests')

    import estimator_validation as ev
    check(tuple(ev.VALIDATION_N_VALS) == (3000, 10000, 30000, 100000),
          'canonical validation lengths exposed')
    check(tuple(ev.VALIDATION_FORCING_OFFSETS) == (-0.8, 0.0, 0.8),
          'canonical validation forcing offsets exposed')
    check(int(ev.VALIDATION_N_REPS) == 16, 'canonical validation repeats exposed')

    for rel in CORE_NOTES:
        check((ROOT / rel).exists(), f'present: {rel}')
    for rel in GENERATED_OUTPUTS:
        check((ROOT / rel).exists(), f'present: {rel}')

    # Scan all live text for stale claims
    live_text = []
    for scan_dir in [ROOT, ROOT / 'notes']:
        for path in scan_dir.iterdir():
            if path.name in {'archive', '__pycache__', 'package_doctor.py'}:
                continue
            if path.is_file() and path.suffix in {'.md', '.py', '.txt'}:
                live_text.append(path.read_text(errors='ignore'))
    blob = '\n'.join(live_text)
    for pat in STALE_PATTERNS:
        check(re.search(pat, blob) is None, f'no stale live claim matching /{pat}/')

    print('=' * 72)
    print('Doctor result: package is consistent.')


if __name__ == '__main__':
    main()
