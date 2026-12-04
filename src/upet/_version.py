from typing import Any, Dict


UPET_AVAILABLE_MODELS = [
    "pet-mad-xs",
    "pet-mad-s",
    "pet-mad-m",
    "pet-omat-xs",
    "pet-omat-s",
    "pet-omat-m",
    "pet-omat-l",
    "pet-omat-xl",
    "pet-oam-l",
    "pet-oam-xl",
    "pet-omad-xs",
    "pet-omad-s",
    "pet-omad-l",
    "pet-omatpes-l",
    "pet-omol-s",
    "pet-omol-m",
    "pet-omol-l",
    "pet-mols-s",
    "pet-sol-xs",
    "pet-sol-s",
    "pet-spice-s",
    "pet-spice-l",
]

DEPRECATED_MODELS: list[str] = []


# DFT-D3(BJ) damping parameters (values from the simple-dftd3 parameter table)
D3BJ_DAMPING_PARAMETERS = {
    "r2scan": {"a1": 0.49484001, "a2": 5.73083694, "s8": 0.78981345},
}


# Checkpoints, as ``<model>-<size>-v<version>``, that can be requested with
# ``dispersion="d3"``: the functional they were trained on (a key of
# ``D3BJ_DAMPING_PARAMETERS``) and the dispersion-pair cutoff in Å
UPET_D3_MODELS: Dict[str, Dict[str, Any]] = {
    "pet-sol-xs-v1.0.0": {"functional": "r2scan", "cutoff": 15.0},
    "pet-sol-s-v1.0.0": {"functional": "r2scan", "cutoff": 20.0},
}

# PET-MAD DOS
PET_MAD_DOS_LATEST_STABLE_VERSION = "1.0"
PET_MAD_DOS_AVAILABLE_VERSIONS = ["1.0"]
