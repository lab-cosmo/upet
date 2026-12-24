import re

import numpy as np
import pytest
from ase.build import bulk, molecule
from metatomic_ase import MetatomicCalculator

from upet import save_upet
from upet._models import get_versions_for_model
from upet._version import UPET_AVAILABLE_MODELS
from upet.ase import UPETCalculator


@pytest.mark.parametrize("model_name", UPET_AVAILABLE_MODELS)
def test_basic_usage(model_name):
    if "-xl" in model_name or "-l" in model_name:
        pytest.skip("Skipping XL models and L models due to large size.")
    atoms = (
        molecule("H2O")
        if any(name in model_name for name in ("spice", "mols"))
        else bulk("C", cubic=True, a=5.43, crystalstructure="diamond")
    )

    model, size = model_name.rsplit("-", 1)
    all_model_versions = get_versions_for_model(model, size)

    for version in all_model_versions:
        calc = UPETCalculator(model=model_name, version=version)
        atoms.calc = calc
        energy = atoms.get_potential_energy()
        forces = atoms.get_forces()
        virial = atoms.get_stress()
        assert isinstance(energy, float)
        assert forces.shape == (len(atoms), 3)
        assert virial.shape == (6,)


@pytest.mark.parametrize("non_conservative", [False, True])
def test_do_gradients_with_energy(non_conservative):
    atoms = bulk("Si", cubic=True, a=5.43, crystalstructure="diamond")
    atoms.rattle(0.05)
    options = dict(
        model="pet-mad-xs",
        version="1.6.0",
        device="cpu",
        non_conservative=non_conservative,
    )
    atoms.calc = UPETCalculator(**options)
    energy = atoms.get_potential_energy()
    assert {"forces", "stress"} <= atoms.calc.results.keys()
    forces = atoms.get_forces()
    stress = atoms.get_stress()

    atoms.calc = UPETCalculator(**options, do_gradients_with_energy=False)
    assert atoms.get_potential_energy() == pytest.approx(energy, abs=1e-5)
    assert "forces" not in atoms.calc.results
    assert "stress" not in atoms.calc.results
    assert atoms.get_forces() == pytest.approx(forces, abs=1e-5)
    assert atoms.get_stress() == pytest.approx(stress, abs=1e-5)


def test_info_change_invalidates_cache():
    atoms = molecule("H2O", vacuum=5.0)
    atoms.calc = UPETCalculator(model="pet-omol-s", device="cpu")
    reference = UPETCalculator(model="pet-omol-s", device="cpu")

    for charge, spin in [(0, 1), (1, 2), (0, 3)]:
        atoms.info = {"charge": charge, "spin": spin}
        reference.reset()
        expected = reference.get_potential_energy(atoms)
        assert atoms.get_potential_energy() == pytest.approx(expected, abs=1e-5)


@pytest.mark.parametrize(
    "size, default, low, high",
    [("xs", 16, 8, 32), ("s", 24, 16, 64), ("m", 32, 24, 72)],
)
def test_num_neighbors(size, default, low, high, tmp_path, monkeypatch):
    """The number of neighbors of PET-MAD-2 can be changed within its training range."""
    atoms = bulk("SiC", "zincblende", a=4.36, cubic=True)
    atoms.rattle(0.05)
    options = {"model": f"pet-mad-{size}", "version": "2.0.0"}

    def evaluate(calculator):
        atoms.calc = calculator
        return atoms.get_potential_energy(), atoms.get_forces()

    energy, forces = evaluate(UPETCalculator(**options))
    default_energy, default_forces = evaluate(
        UPETCalculator(**options, num_neighbors=default)
    )
    np.testing.assert_allclose(default_energy, energy, atol=1e-5)
    np.testing.assert_allclose(default_forces, forces, atol=1e-5)

    for num_neighbors in (low, high):
        calc = UPETCalculator(**options, num_neighbors=num_neighbors)
        new_energy, new_forces = evaluate(calc)
        assert np.abs(new_forces - forces).max() > 1e-3
        np.testing.assert_allclose(new_energy, energy, atol=0.05 * len(atoms))
        np.testing.assert_allclose(new_forces, forces, atol=0.5)

    # the value is stored in the saved models
    monkeypatch.chdir(tmp_path)
    save_upet(model="pet-mad", size=size, version="2.0.0", num_neighbors=high)
    path = f"pet-mad-{size}-v2.0.0-{high}neighbors.pt"
    saved_energy, saved_forces = evaluate(
        MetatomicCalculator(path, uncertainty_threshold=None)
    )
    np.testing.assert_allclose(saved_energy, new_energy, atol=1e-5)
    np.testing.assert_allclose(saved_forces, new_forces, atol=1e-5)


def test_num_neighbors_errors():
    message = (
        "`num_neighbors` must be within [8, 32], the range this model was trained "
        "with, got 33"
    )
    with pytest.raises(ValueError, match=re.escape(message)):
        UPETCalculator(model="pet-mad-xs", version="2.0.0", num_neighbors=33)

    message = (
        "`num_neighbors` can not be set to 20: this model was trained with a fixed "
        "number of neighbors (16). Only models trained with "
        "`variable_num_neighbors_adaptive` support changing it."
    )
    with pytest.raises(ValueError, match=re.escape(message)):
        UPETCalculator(model="pet-mad-xs", version="1.6.0", num_neighbors=20)
