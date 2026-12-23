"""Tests for the import paths removed when ``upet`` was restructured: they must raise an
error naming the new ones."""

import importlib
import re

import pytest


@pytest.mark.parametrize(
    "module, name, replacements",
    [
        (
            "upet.calculator",
            "UPETCalculator",
            [
                "from upet.ase import UPETCalculator",
                "from upet.ase.dos import PETMADDOSCalculator",
            ],
        ),
        (
            "upet.explore",
            "PETMADFeaturizer",
            ["from upet.ase.explore import PETMADFeaturizer"],
        ),
        ("upet.utils", "align_dos", ["from upet.ase.dos.utils import align_dos"]),
    ],
)
def test_removed_import_paths(module, name, replacements):
    message = f"{module}.* has been removed; use `{re.escape(replacements[0])}`"
    with pytest.raises(ImportError, match=message) as error:
        exec(f"from {module} import {name}", {})

    for replacement in replacements:
        assert replacement in str(error.value)
        new_module, new_name = re.fullmatch(
            r"from (\S+) import (\S+)", replacement
        ).groups()
        assert hasattr(importlib.import_module(new_module), new_name)
