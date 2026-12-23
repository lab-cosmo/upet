"""Removed: use :mod:`upet.ase` / :mod:`upet.ase.dos` instead."""

raise ImportError(
    "upet.calculator has been removed; use `from upet.ase import UPETCalculator` "
    "and `from upet.ase.dos import PETMADDOSCalculator` instead."
)
