import re

import numpy as np
import pytest
from ase import Atoms
from ase.build import molecule

from upet._version import UPET_D3_MODELS
from upet.ase import UPETCalculator


# D3 energy of `ethanol()`, to ensure that the D3 correction is applied correctly for
# models that support it, since different models have different D3 settings, and hence
# different D3 energies
D3_ENERGIES = {
    "pet-sol-xs-v1.0.0": -0.0300407410,
    "pet-sol-s-v1.0.0": -0.0300712585,
}


ENSEMBLE_WARNING = (
    "`dispersion='d3'` is only applied to the energy, not to the energy ensemble: "
    "the energy, forces and stress ensembles do not include the dispersion "
    "correction, and are not centered on the predictions. The uncertainties, which "
    "only depend on the spread of the ensembles, are not affected."
)


def ethanol() -> Atoms:
    atoms = molecule("CH3CH2OH")
    atoms.center(vacuum=6.0)
    atoms.pbc = True
    return atoms


def test_every_d3_model_has_a_reference_energy():
    assert sorted(D3_ENERGIES) == sorted(UPET_D3_MODELS)


@pytest.mark.parametrize("checkpoint_name", sorted(D3_ENERGIES))
def test_d3_energy(checkpoint_name):
    model_name, version = checkpoint_name.rsplit("-v", 1)
    atoms = ethanol()
    atoms.calc = UPETCalculator(model=model_name, version=version, device="cpu")
    energy = atoms.get_potential_energy()

    with pytest.warns(UserWarning, match=re.escape(ENSEMBLE_WARNING)):
        atoms.calc = UPETCalculator(
            model=model_name, version=version, device="cpu", dispersion="d3"
        )

    assert np.isclose(
        atoms.get_potential_energy() - energy, D3_ENERGIES[checkpoint_name], atol=1e-6
    )


def test_d3_warns_non_conservative():
    message = (
        "`non_conservative=True` is used with `dispersion='d3'`, but the dispersion "
        "correction is only applied to the energy, and hence to the conservative "
        "forces and stress: the non-conservative outputs do not include it."
    )
    with (
        pytest.warns(UserWarning, match=re.escape(message)),
        pytest.warns(UserWarning, match=re.escape(ENSEMBLE_WARNING)),
    ):
        UPETCalculator(
            model="pet-sol-xs",
            version="1.0.0",
            dispersion="d3",
            non_conservative=True,
        )


def test_d3_unknown_correction():
    message = "Unknown dispersion correction 'd4', the only supported one is 'd3'"
    with pytest.raises(ValueError, match=re.escape(message)):
        UPETCalculator(model="pet-sol-xs", dispersion="d4")  # type: ignore[arg-type]


def test_d3_unavailable_model():
    message = (
        "The D3 dispersion correction is not available for the checkpoint "
        "'pet-mad-xs-v1.5.0'. It is available for: ['pet-sol-s-v1.0.0', "
        "'pet-sol-xs-v1.0.0']. To add it to other models yourself, see "
        "https://lab-cosmo.github.io/upet/latest/usage/ase.html#ase-dispersion"
    )
    with pytest.raises(ValueError, match=re.escape(message)):
        UPETCalculator(model="pet-mad-xs", version="1.5.0", dispersion="d3")
