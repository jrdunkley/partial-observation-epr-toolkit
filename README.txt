PARTIAL-INFORMATION IRREVERSIBILITY TOOLKIT
============================================

Toolkit for the 4-state benchmark and flashing-ratchet contrast case.
Meant to be used as a tool, not only read as a result.

See QUICK_START.txt for what to run and in what order.


WHAT IT CONTAINS
----------------

For the 4-state benchmark:
    - an exact benchmark layer (benchmark_exact.py)
    - an exact compact-memory compression result (alphabet_compression.py)
    - a finite-data calibration harness (estimator_validation.py)
    - a scoped observer-design search (observer_design.py)

For the flashing ratchet:
    - an exact semi-Markov sequence-order contrast case (ratchet_exact.py)
    - an honest negative compression result
    - a matched observer-design search that fails cleanly


FOLDER LAYOUT
-------------

    package/
        *.py                Code modules (run from here)
        run_package.py      Single entry point for all commands
        package_doctor.py   Fast integrity checks
        requirements.txt    Python dependencies
        QUICK_START.txt     What to run, in what order
        README.txt          This file
        notes/              Technical notes (.txt)
        figures/            Generated plots (.pdf, .png)


CURRENTLY
----------------------

Positive benchmark result (4-state):
    - transformed sigma_WTD is exactly zero
    - the 4-symbol second-order parity lift matches the full transformed
      target to machine precision
    - threshold-2 is near-exact at 98.755405% retention

Negative contrast result (ratchet):
    - no compact exact lift appears in the searched family
    - best 4-symbol retention is about 16%
    - best 5-symbol retention is about 53%


LIMITS
------------

    - The observer-design layer is a scoped heuristic, not a universal
      design theorem.
    - The validation harness is calibrated and honest, but restrained (192 runs).


DEPENDENCIES
------------

See requirements.txt.  Just numpy, scipy, matplotlib.
