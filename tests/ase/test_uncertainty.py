import re
import warnings

import numpy as np
import pytest
from ase.build import bulk
from metatomic.torch import ModelOutput

from upet._models import get_versions_for_model
from upet._version import UPET_AVAILABLE_MODELS
from upet.ase import UPETCalculator


def _supported_structure(model):
    """A diamond crystal of an element ``model`` was trained on."""
    if model == "pet-mols":  # organic elements only
        return bulk("C", cubic=True, a=3.57, crystalstructure="diamond")
    return bulk("Si", cubic=True, a=5.43, crystalstructure="diamond")


@pytest.mark.parametrize("model_name", UPET_AVAILABLE_MODELS)
def test_uncertainty_quantification(model_name):
    if "-xl" in model_name or "-l" in model_name:
        pytest.skip("Skipping XL models and L models due to large size.")
    model, size = model_name.rsplit("-", 1)
    all_model_versions = get_versions_for_model(model, size)

    atoms = _supported_structure(model)

    for version in all_model_versions:
        calc = UPETCalculator(
            model=model_name,
            version=version,
        )
        if not calc.supports_uncertainty:
            message = (
                "Energy uncertainty is not available for the "
                "selected model. The documentation lists the models providing "
                "uncertainty estimates."
            )
            with pytest.raises(NotImplementedError, match=re.escape(message)):
                calc.get_energy_uncertainty(atoms)
        else:
            energy_uncertainty = calc.get_energy_uncertainty(atoms)
            energy_ensemble = calc.get_energy_ensemble(atoms)

            atoms.calc = calc
            energy = atoms.get_potential_energy()

            assert np.allclose(np.mean(energy_ensemble), energy, atol=1e-6)
            assert np.allclose(energy_uncertainty, np.std(energy_ensemble), atol=3e-1)

            # getting uncertainty and ensemble without an `atoms` parameter
            energy_uncertainty_2 = calc.get_energy_uncertainty()
            energy_ensemble_2 = calc.get_energy_ensemble()
            assert np.allclose(energy_uncertainty, energy_uncertainty_2, atol=1e-6)
            assert np.allclose(energy_ensemble, energy_ensemble_2, atol=1e-6)


@pytest.mark.parametrize("model_name", UPET_AVAILABLE_MODELS)
def test_gradient_ensemble_uncertainty_quantification(model_name):
    if "-xl" in model_name or "-l" in model_name:
        pytest.skip("Skipping XL models and L models due to large size.")
    model, size = model_name.rsplit("-", 1)
    all_model_versions = get_versions_for_model(model, size)

    atoms = _supported_structure(model)

    for version in all_model_versions:
        calc = UPETCalculator(
            model=model_name,
            version=version,
        )
        if not calc.supports_uncertainty:
            message = (
                "Energy ensemble is required for calculating the gradient ensemble "
                "uncertainty (forces, stress), but is not available for the selected "
                "model. The documentation lists the models providing uncertainty "
                "estimates."
            )
            with pytest.raises(NotImplementedError, match=re.escape(message)):
                calc.get_forces_uncertainty(atoms)
        else:
            forces_uncertainty = calc.get_forces_uncertainty(atoms)
            forces_ensemble = calc.get_forces_ensemble(atoms)
            stress_uncertainty = calc.get_stress_uncertainty(atoms)
            stress_ensemble = calc.get_stress_ensemble(atoms)

            n_atoms = len(atoms)
            assert forces_ensemble.shape[:2] == (n_atoms, 3)
            assert forces_uncertainty.shape == (n_atoms, 3)
            assert stress_ensemble.shape[0] == 6
            assert stress_uncertainty.shape == (6,)

            atoms.calc = calc
            assert np.allclose(
                np.mean(forces_ensemble, axis=2), atoms.get_forces(), atol=1e-4
            )
            assert np.allclose(
                np.mean(stress_ensemble, axis=1), atoms.get_stress(), atol=1e-4
            )

            # every member is translationally invariant, since the mean over atoms is
            # subtracted from each of them
            assert np.allclose(forces_ensemble.sum(axis=0), 0.0, atol=1e-8)


def test_direct_forces_stress_uncertainty_quantification():
    atoms = bulk("Si", cubic=True, a=5.43, crystalstructure="diamond")
    calc = UPETCalculator(model="pet-mad-xs", version="2.0.0")
    nc_calc = UPETCalculator(model="pet-mad-xs", version="2.0.0", non_conservative=True)

    atoms.calc = calc
    forces = atoms.get_forces()
    stress = atoms.get_stress()
    atoms.calc = nc_calc
    nc_forces = atoms.get_forces()
    nc_stress = atoms.get_stress()

    forces_uncertainty = calc.get_forces_uncertainty(atoms)
    forces_ensemble = calc.get_forces_ensemble(atoms)
    nc_forces_uncertainty = nc_calc.get_forces_uncertainty(atoms)
    nc_forces_ensemble = nc_calc.get_forces_ensemble(atoms)

    stress_uncertainty = calc.get_stress_uncertainty(atoms)
    stress_ensemble = calc.get_stress_ensemble(atoms)
    nc_stress_uncertainty = nc_calc.get_stress_uncertainty(atoms)
    nc_stress_ensemble = nc_calc.get_stress_ensemble(atoms)

    n_atoms = len(atoms)
    assert forces_ensemble.shape[:2] == (n_atoms, 3)
    assert forces_uncertainty.shape == (n_atoms, 3)
    assert stress_ensemble.shape[0] == 6
    assert stress_uncertainty.shape == (6,)
    assert nc_forces_ensemble.shape[:2] == (n_atoms, 3)
    assert nc_forces_uncertainty.shape == (n_atoms, 3)
    assert nc_stress_ensemble.shape[0] == 6
    assert nc_stress_uncertainty.shape == (6,)

    assert np.allclose(forces_uncertainty, np.std(forces_ensemble, axis=2), atol=1e-6)
    assert np.allclose(stress_uncertainty, np.std(stress_ensemble, axis=1), atol=1e-6)
    assert np.allclose(
        nc_forces_uncertainty, np.std(nc_forces_ensemble, axis=2), atol=1e-6
    )
    assert np.allclose(
        nc_stress_uncertainty, np.std(nc_stress_ensemble, axis=1), atol=1e-6
    )

    assert np.allclose(np.mean(forces_ensemble, axis=2), forces, atol=1e-4)
    assert np.allclose(np.mean(nc_forces_ensemble, axis=2), nc_forces, atol=1e-4)
    assert np.allclose(np.mean(stress_ensemble, axis=1), stress, atol=1e-4)
    assert np.allclose(np.mean(nc_stress_ensemble, axis=1), nc_stress, atol=1e-4)


def test_direct_forces_stress_uncertainty_quantification_raises_errors():
    atoms = bulk("Si", cubic=True, a=5.43, crystalstructure="diamond")

    calc = UPETCalculator(model="pet-mad-s", version="1.5.0", non_conservative=True)
    # no shipped model carries a direct forces ensemble; LLPR checkpoints trained
    # with a non-conservative forces head do
    message = (
        "Non-conservative {quantity} uncertainty/ensemble is not available for the "
        "selected model. Consider switching-off `non-conservative` mode. "
        "The documentation lists the models providing uncertainty estimates "
        "for non-conservative outputs."
    )
    with pytest.raises(
        NotImplementedError,
        match=re.escape(message.format(quantity="force")),
    ):
        calc.get_forces_uncertainty(atoms)
    with pytest.raises(
        NotImplementedError,
        match=re.escape(message.format(quantity="force")),
    ):
        calc.get_forces_ensemble(atoms)
    with pytest.raises(
        NotImplementedError,
        match=re.escape(message.format(quantity="stress")),
    ):
        calc.get_stress_uncertainty(atoms)
    with pytest.raises(
        NotImplementedError,
        match=re.escape(message.format(quantity="stress")),
    ):
        calc.get_stress_ensemble(atoms)


@pytest.mark.parametrize(
    "model_name, ensemble_std, llpr",
    [
        ("pet-mad-xs", 0.13865262, 0.16813846),
        ("pet-mad-s", 0.07942930, 0.10285059),
    ],
)
def test_legacy_non_conservative_forces_uncertainty(model_name, ensemble_std, llpr):
    """The per-atom uncertainties of the published checkpoints must stay the ones they
    were calibrated for (reference values from metatrain 2026.4.1), instead of being
    scaled twice."""
    atoms = bulk("SiC", "zincblende", a=4.36, cubic=True)
    atoms.rattle(0.05)
    calc = UPETCalculator(model=model_name, version="1.6.0")

    uncertainty = calc.get_forces_uncertainty(atoms, non_conservative=True)
    np.testing.assert_allclose(uncertainty.mean(), ensemble_std, rtol=1e-3)

    outputs = {
        "mtt::aux::non_conservative_force_uncertainty": ModelOutput(sample_kind="atom")
    }
    results = calc.calculator.run_model(atoms, outputs)
    for result in results.values():
        values = result.block().values.detach().numpy()
        np.testing.assert_allclose(values.mean(), llpr, rtol=1e-3)


def test_nan_non_conservative_stress_uncertainty_raises_error():
    atoms = bulk("Si", cubic=True, a=5.43, crystalstructure="diamond")
    calc = UPETCalculator(model="pet-mad-xs", version="1.6.0")
    message = (
        "Non-conservative stress uncertainties/ensembles are not available for PET-MAD "
        "v1.6.0, whose checkpoints only give NaN. Use the conservative ones, or "
        "PET-MAD v2.0.0."
    )
    for method in (calc.get_stress_uncertainty, calc.get_stress_ensemble):
        with pytest.raises(NotImplementedError, match=re.escape(message)):
            method(atoms, non_conservative=True)


def test_uncertainty_threshold_with_variant():
    atoms = bulk("Si", cubic=True, a=5.43, crystalstructure="diamond")
    atoms.calc = UPETCalculator(
        model="pet-mad-xs",
        version="2.0.0",
        variants={"energy": "nsp"},
        uncertainty_threshold=1e-6,
    )
    message = (
        "Some of the atomic energy uncertainties are larger than the threshold of "
        "1e-06 eV. The prediction is above the threshold for atoms [0 1 2 3 4 5 6 7]."
    )
    with pytest.warns(UserWarning, match=re.escape(message)):
        atoms.get_potential_energy()


@pytest.mark.parametrize(
    "rotational_average", [False, {"max_angular_momentum_grid": 3, "batch_size": 8}]
)
def test_uncertainty_threshold_warns_once(rotational_average):
    """The warning must not be repeated at every step of a simulation."""
    atoms = bulk("Si", cubic=True, a=5.43, crystalstructure="diamond")
    with warnings.catch_warnings(record=True) as caught:
        # only show each warning once, like Python does by default
        warnings.simplefilter("default")
        atoms.calc = UPETCalculator(
            model="pet-mad-xs",
            version="2.0.0",
            rotational_average=rotational_average,
            uncertainty_threshold=1e-6,
        )
        for step in range(3):
            atoms.rattle(0.01, seed=step)
            atoms.get_potential_energy()

    messages = [str(warning.message) for warning in caught]
    assert sum("larger than the threshold" in message for message in messages) == 1
    assert not any("running in float32" in message for message in messages)


@pytest.mark.parametrize(
    "rotational_average", [False, {"max_angular_momentum_grid": 3, "batch_size": 8}]
)
def test_energy_variant(rotational_average):
    """The ``nsp`` energy of PET-MAD v2.0.0 only differs by its reference."""
    atoms = bulk("Si", cubic=True, a=5.43, crystalstructure="diamond")
    atoms.rattle(0.05)
    energies, others = [], []
    for variants in (None, {"energy": "nsp"}):
        calc = UPETCalculator(
            model="pet-mad-xs",
            version="2.0.0",
            variants=variants,
            rotational_average=rotational_average,
        )
        atoms.calc = calc
        energies.append(atoms.get_potential_energy())
        others.append(
            [
                atoms.get_forces(),
                atoms.get_stress(),
                calc.get_energy_uncertainty(),
                calc.get_energy_ensemble() - energies[-1],
                calc.get_forces_uncertainty(),
                calc.get_stress_uncertainty(),
                calc.get_forces_uncertainty(non_conservative=True),
                calc.get_stress_uncertainty(non_conservative=True),
            ]
        )

    assert abs(energies[1] - energies[0]) > 1.0
    for default, nsp in zip(*others, strict=True):
        np.testing.assert_allclose(nsp, default, atol=1e-4)


def test_pet_mols_rejects_unsupported_elements():
    """The elements PET-MOLS was not trained on must not be silently accepted."""
    calc = UPETCalculator(model="pet-mols-s", version="1.1.0")
    atoms = bulk("Si", cubic=True, a=5.43, crystalstructure="diamond")
    with pytest.raises(Exception, match="does not support the atomic type '14'"):
        calc.get_energy_uncertainty(atoms)


def test_uncertainty_with_rotational_averaging():
    atoms = bulk("Si", cubic=True, a=5.43, crystalstructure="diamond")
    atoms.rattle(0.05)
    calc = UPETCalculator(
        model="pet-mad-xs",
        version="2.0.0",
        rotational_average={"max_angular_momentum_grid": 3, "batch_size": 8},
    )
    plain_calc = UPETCalculator(model="pet-mad-xs", version="2.0.0")

    # the energy uncertainty and ensemble are averaged over rotations, like the
    # energy itself: close to, but not exactly, the ones of the plain model
    averaged = calc.get_energy_uncertainty(atoms)
    plain = plain_calc.get_energy_uncertainty(atoms)
    assert not np.allclose(averaged, plain, rtol=0.0, atol=1e-8)
    np.testing.assert_allclose(averaged, plain, rtol=0.1)

    # the forces and stress ensembles are not averaged
    np.testing.assert_allclose(
        calc.get_forces_uncertainty(atoms, non_conservative=True),
        plain_calc.get_forces_uncertainty(atoms, non_conservative=True),
        atol=1e-6,
    )
    np.testing.assert_allclose(
        calc.get_forces_uncertainty(atoms),
        plain_calc.get_forces_uncertainty(atoms),
        atol=1e-6,
    )
    np.testing.assert_allclose(
        calc.get_stress_uncertainty(atoms),
        plain_calc.get_stress_uncertainty(atoms),
        atol=1e-6,
    )
