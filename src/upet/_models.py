import logging
import os
import re
import warnings
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union

import torch
from huggingface_hub import HfApi, hf_hub_download
from metatensor.torch import Labels, TensorMap
from metatomic.torch import AtomisticModel, System
from metatomic.torch.o3 import SymmetrizedModel
from metatrain.llpr import LLPRUncertaintyModel
from metatrain.utils.data.match_tmaps import match_layout
from metatrain.utils.io import load_model as load_metatrain_model
from metatrain.utils.wrapper import MetatrainModel
from packaging.version import Version

from ._metadata import get_upet_metadata
from ._version import DEPRECATED_MODELS


CHECKPOINT_NAME_PATTERN = re.compile(
    r"^(?P<model>pet-[\w]+)-(?P<size>xs|s|m|l|xl)-v?(?P<version>\d+\.\d+\.\d+)\.ckpt$"
)


@lru_cache(maxsize=1)
def _get_upet_repo_files() -> List[str]:
    """Cached listing of files in the lab-cosmo/upet repository models folder."""
    hf_api = HfApi()
    repo_files = hf_api.list_repo_files("lab-cosmo/upet")
    return [f[7:] for f in repo_files if f.startswith("models/")]


def get_available_models() -> List[str]:
    """Get all available base model names from the HuggingFace repository.

    :return: Sorted list of base model names (e.g., ["pet-mad", "pet-omat", ...])
    """
    files = _get_upet_repo_files()
    models = set()
    for f in files:
        match = CHECKPOINT_NAME_PATTERN.match(f)
        if match:
            models.add(match.group("model"))
    return sorted(models)


def get_sizes_for_model(model: str) -> List[str]:
    """Get all available sizes for a given model from the cached repo files.

    :param model: Base model name (e.g., "pet-mad", "pet-omat")
    :return: Sorted list of available sizes
    """
    files = _get_upet_repo_files()
    prefix = f"{model}-"
    model_files = [f for f in files if f.startswith(prefix) and f.endswith(".ckpt")]
    sizes = [f.split(prefix)[1].split("-")[0] for f in model_files]
    return sorted(set(sizes))


def get_versions_for_model(model: str, size: str) -> List[Version]:
    """Get all available versions for a given model/size from the cached repo files.

    :param model: Base model name (e.g., "pet-mad", "pet-omat")
    :param size: Model size (e.g., "s", "m", "l")
    :return: Sorted list of available versions
    """
    files = _get_upet_repo_files()
    prefix = f"{model}-{size}-"
    model_files = [f for f in files if f.startswith(prefix) and f.endswith(".ckpt")]
    versions = [Version(f.split(prefix)[1].split(".ckpt")[0]) for f in model_files]
    return sorted(set(versions))


def parse_checkpoint_filename(
    path: str,
) -> Union[Tuple[str, str, Version], Tuple[None, None, None]]:
    """
    Try to parse model, size, and version from a checkpoint filename.

    Returns (model, size, version) if filename matches standard pattern,
    (None, None, None) otherwise.

    Examples:
        "pet-mad-s-v1.0.2.ckpt" -> ("pet-mad", "s", Version("1.0.2"))
        "model.ckpt" -> (None, None, None)
    """
    filename = os.path.basename(path)
    match = CHECKPOINT_NAME_PATTERN.match(filename)
    if match:
        return (
            match.group("model"),
            match.group("size"),
            Version(match.group("version")),
        )
    return (None, None, None)


def upet_resolve_model(
    model: str,
    requested_size: Optional[str] = None,
    requested_version: Optional[str] = None,
) -> Tuple[str, Version]:
    """
    Resolve size and version for a UPET model in a single operation.

    :param model: Base model name (e.g., "pet-mad", "pet-omat")
    :param requested_size: Specific size to use, or None for default
    :param requested_version: Specific version or "latest"/None for newest
    :return: Tuple of (size, version)
    """
    all_model_sizes = get_sizes_for_model(model)

    # Resolve size
    if requested_size is not None:
        if requested_size in all_model_sizes:
            size = requested_size
        else:
            raise ValueError(
                f"Requested size {requested_size} not available for model {model}. "
                f"Available sizes are: {all_model_sizes}"
            )
    elif "s" in all_model_sizes:
        size = "s"
    elif "m" in all_model_sizes:
        size = "m"
    elif "xs" in all_model_sizes:
        size = "xs"
    elif "l" in all_model_sizes:
        size = "l"
    elif "xl" in all_model_sizes:
        size = "xl"
    else:
        raise ValueError(f"No sizes found for model {model}")

    all_model_versions = get_versions_for_model(model, size)

    # Resolve version
    if requested_version is None or requested_version == "latest":
        version = max(all_model_versions)
    else:
        if not isinstance(requested_version, Version):
            requested_version = Version(requested_version)
        if requested_version in all_model_versions:
            version = requested_version
        elif f"{model}-{size}-v{requested_version}" == "pet-oam-l-v0.1.0":
            raise ValueError(
                "`pet-oam-l-v0.1.0` was a copy of `pet-omat-l-v0.1.0`, hence it was "
                "removed. Use `pet-oam-l-v0.1.1`"
            )
        else:
            raise ValueError(
                f"Requested version {requested_version} not available for model "
                f"{model} size {size}. Available versions are: "
                f"{list(str(v) for v in all_model_versions)}"
            )

    return size, version


def _resolve_and_download_checkpoint(
    model: str,
    size: Optional[str] = None,
    version: Optional[Union[str, Version]] = "latest",
) -> Tuple[str, Version, str]:
    """
    Resolve size/version for a UPET model and download its checkpoint from
    the ``lab-cosmo/upet`` HuggingFace repository, caching it locally.

    Shared by :func:`_get_upet_exported_atomistic_model` and
    :class:`upet.nvalchemi.UPETWrapper`'s ``from_checkpoint``.

    :param model: Base model name (e.g., "pet-mad", "pet-omat")
    :param size: Specific size to use, or None for the default
    :param version: Specific version, or "latest"/None for the newest
    :return: Tuple of (resolved size, resolved version, local checkpoint path)
    """
    # Resolve size and version via upet_resolve_model, which handles
    # defaults (prefers 's'), validates against available checkpoints,
    # and correctly resolves "latest" to an actual version number.
    # Previously, passing version="latest" would reach hf_hub_download
    # as None and produce a broken "pet-mad-s-vNone" filename.
    requested_version = (
        None if (version is None or version == "latest") else str(version)
    )
    size, version = upet_resolve_model(
        model=model,
        requested_size=size,
        requested_version=requested_version,
    )

    model_name = f"{model}-{size}-v{version}"
    if model_name in DEPRECATED_MODELS:
        warn_msg = (
            f"Model {model_name} is deprecated and may not be supported in "
            "future versions. Please switch to a newer model for better "
            "performance and support."
        )
        warnings.warn(warn_msg, category=DeprecationWarning, stacklevel=2)

    model_string = f"{model_name}.ckpt"
    logging.info(f"Loading pre-trained model: {model_string}")
    path = hf_hub_download(
        repo_id="lab-cosmo/upet",
        filename=model_string,
        subfolder="models",
    )
    return size, version, path


class _LegacyLLPRUncertaintyModel(LLPRUncertaintyModel):
    """LLPR model of a checkpoint written before metatrain 2026.5.

    metatrain multiplies the uncertainties and ensemble deviations by the scales of
    the target since then, while the multipliers calibrated before already include
    them. It corrects the multipliers when upgrading a checkpoint, but can not do so
    for per-atom targets, which have one scale for each atomic type and a single
    multiplier. Their uncertainties would be scaled twice, so do not scale them here,
    which gives the same values as the versions the checkpoints were calibrated with.
    """

    # targets whose multipliers already include the scales
    scaled_multipliers: List[str]

    def _to_target_units(
        self,
        systems: List[System],
        name: str,
        tensor: TensorMap,
        selected_atoms: Optional[Labels],
    ) -> TensorMap:
        # same as the parent class (TorchScript does not support `super()`), except
        # for the condition on `scaled_multipliers`
        scaler = self.model.scaler
        if scaler is not None and name in scaler.dataset_info.targets:
            layout = scaler.dataset_info.targets[name].layout
            tensor = match_layout(
                tensor, layout, target_info_layout=layout, systems=systems
            )
            if name not in self.scaled_multipliers:
                scaled: Dict[str, TensorMap] = scaler.apply_scales(
                    systems, {name: tensor}, selected_atoms=selected_atoms
                )
                tensor = scaled[name]
        layout = self.model.dataset_info.targets[name].layout
        return match_layout(tensor, layout, target_info_layout=layout, systems=systems)


# raised by metatrain for each target whose multipliers it can not correct
_UNCORRECTED_MULTIPLIERS = re.compile(
    r"the uncertainty of the per-atom target '(?P<target>[^']+)' in this LLPR "
    r"checkpoint from before version 7 is no longer calibrated"
)


def load_checkpoint(path: Union[str, Path]) -> MetatrainModel:
    """Load a metatrain checkpoint of any version, keeping the uncertainties it was
    calibrated for.

    The checkpoint itself is never modified, see
    :py:class:`_LegacyLLPRUncertaintyModel` for the correction made to the model.
    """
    with warnings.catch_warnings(record=True) as caught:
        # only record the warnings handled below, and leave the other filters as is
        warnings.filterwarnings("always", message=_UNCORRECTED_MULTIPLIERS.pattern)
        warnings.filterwarnings(
            action="ignore",
            message="PET assumes that Cartesian tensors of rank 2 are stress-like",
        )
        model = load_metatrain_model(path)
    if not isinstance(model, MetatrainModel):
        raise ValueError(f"'{path}' is an exported model, not a metatrain checkpoint")

    uncorrected = set()
    for warning in caught:
        match = _UNCORRECTED_MULTIPLIERS.match(str(warning.message))
        if match is None:
            warnings.warn_explicit(
                warning.message, warning.category, warning.filename, warning.lineno
            )
        else:
            uncorrected.add(match.group("target"))

    if len(uncorrected) > 0:
        core = model.core
        if type(core) is not LLPRUncertaintyModel or not uncorrected.issubset(
            core.targets.keys()
        ):
            raise RuntimeError(
                f"can not correct the uncertainties of {sorted(uncorrected)} in "
                f"'{path}', this is likely an incompatibility with the installed "
                "version of metatrain"
            )
        core.__class__ = _LegacyLLPRUncertaintyModel
        core.scaled_multipliers = sorted(uncorrected)

    return model


def without_uncertainties(model: MetatrainModel) -> MetatrainModel:
    """The model wrapped by an uncertainty model, or ``model`` if it is not one."""
    if isinstance(model.core, LLPRUncertaintyModel):
        return model.core.model
    return model


def set_num_neighbors(model: MetatrainModel, num_neighbors: int) -> None:
    """Set the target number of neighbors of the adaptive cutoff of a PET model.

    This must be done before exporting the model, and is only possible within the
    range used for training.
    """
    pet = without_uncertainties(model).core
    default = pet.hypers["num_neighbors_adaptive"]
    if default is None:
        raise ValueError(
            "`num_neighbors` can not be set: this model does not use the adaptive "
            "cutoff, and considers all the neighbors within the cutoff radius."
        )

    variable_range = pet.hypers["variable_num_neighbors_adaptive"]
    if variable_range is None and num_neighbors != default:
        raise ValueError(
            f"`num_neighbors` can not be set to {num_neighbors}: this model was "
            f"trained with a fixed number of neighbors ({default}). Only models "
            "trained with `variable_num_neighbors_adaptive` support changing it."
        )
    if variable_range is not None:
        low, high = variable_range
        if not low <= num_neighbors <= high:
            raise ValueError(
                f"`num_neighbors` must be within [{low}, {high}], the range this "
                f"model was trained with, got {num_neighbors}"
            )

    pet.set_num_neighbors_adaptive(num_neighbors, variable_range)


def symmetrize_model(
    model: AtomisticModel, rotational_average: Union[bool, Mapping[str, Any]]
) -> AtomisticModel:
    """Average the outputs of ``model`` over rotations, with the options of
    ``SymmetrizedModel.wrap`` or the default ones for ``True``."""
    options = {} if isinstance(rotational_average, bool) else rotational_average
    # The default grid of `SymmetrizedModel` depends on the outputs of the model. For
    # the ones without non-conservative outputs, it only has symmetries of cubic cells.
    return SymmetrizedModel.wrap(model, **{"max_angular_momentum_grid": 5, **options})


def _get_upet_exported_atomistic_model(
    model: Optional[str] = None,
    size: Optional[str] = None,
    version: Optional[Union[str, Version]] = "latest",
    checkpoint_path: Optional[Union[str, Path]] = None,
    num_neighbors: Optional[int] = None,
) -> AtomisticModel:
    """
    Internal helper to load a UPET AtomisticModel without caching or TorchScript.

    This function is separate from get_upet() to allow for caching and post-processing
    in the public API function.
    """
    assert model is None or isinstance(model, str)
    assert size is None or isinstance(size, str)
    assert version is None or isinstance(version, (str, Version))
    assert checkpoint_path is None or isinstance(checkpoint_path, (str, Path))

    if checkpoint_path is not None:
        # Try to parse info from checkpoint filename
        model, size, version = parse_checkpoint_filename(str(checkpoint_path))
        logging.info(f"Loading model from checkpoint: {checkpoint_path}")
        path = checkpoint_path
    else:
        if model is None:
            raise ValueError("'model' is required when not using checkpoint_path")

        size, version, path = _resolve_and_download_checkpoint(model, size, version)

    loaded_model = load_checkpoint(path)

    # Old checkpoints keep their metadata on the architecture, where the empty one of
    # the wrapper takes precedence when exporting.
    if not loaded_model.metadata.name:
        pet_metadata = without_uncertainties(loaded_model).core.metadata
        loaded_model.metadata = (
            pet_metadata
            if pet_metadata.name
            else get_upet_metadata(model=model, size=size, version=str(version))
        )

    if num_neighbors is not None:
        set_num_neighbors(loaded_model, num_neighbors)

    return loaded_model.export()


def get_upet(
    *,
    model: Optional[str] = None,
    size: Optional[str] = None,
    version: Optional[Union[str, Version]] = "latest",
    checkpoint_path: Optional[Union[str, Path]] = None,
    num_neighbors: Optional[int] = None,
) -> AtomisticModel:
    """Get a metatomic ``AtomisticModel`` for a UPET MLIP.

    :param model: name of the UPET model. Required when not using checkpoint_path,
        or when checkpoint_path has non-standard naming.
    :param size: size of the UPET model. Required when not using checkpoint_path,
        or when checkpoint_path has non-standard naming.
    :param version: version of the UPET model.
    :param checkpoint_path: path to a checkpoint file to load the model from.
        If the filename follows standard naming (e.g., "pet-mad-s-v1.0.2.ckpt"),
        model/size/version are extracted automatically, while the `model` and
        `version` parameters are ignored.
    :param num_neighbors: target number of neighbors of the adaptive cutoff. Only
        available for models trained with a variable number of neighbors, and must
        be within the training range (``variable_num_neighbors_adaptive``). If
        ``None``, the default of the model is used.
    """
    exported_model = _get_upet_exported_atomistic_model(
        model=model,
        size=size,
        version=version,
        checkpoint_path=checkpoint_path,
        num_neighbors=num_neighbors,
    )

    # TorchScript the inner model
    for parameter in exported_model.parameters():
        parameter.requires_grad = False
    exported_model = exported_model.eval()
    exported_model = torch.jit.script(exported_model)

    return AtomisticModel(
        module=exported_model,
        metadata=exported_model.metadata(),
        capabilities=exported_model.capabilities(),
    )


def save_upet(
    *,
    model: Optional[str] = None,
    size: Optional[str] = None,
    version: Optional[Union[str, Version]] = "latest",
    checkpoint_path: Optional[Union[str, Path]] = None,
    output: Optional[Union[str, Path]] = None,
    num_neighbors: Optional[int] = None,
    rotational_average: Union[bool, Mapping[str, Any]] = False,
):
    """
    Save the UPET model to a TorchScript file. These files can be used with
    LAMMPS and other tools to run simulations without Python.

    :param model: name of the UPET model.
    :param size: size of the UPET model.
    :param version: UPET version to use. Defaults to the latest stable version.
    :param checkpoint_path: path to a checkpoint file to load the model from.
    :param output: path for the output model. Defaults to "{model}-{size}-v{version}.pt"
        or "model.pt" for non-standard checkpoint names, with
        "-{num_neighbors}neighbors" and "-symmetrized" before the extension when using
        these options.
    :param num_neighbors: target number of neighbors of the adaptive cutoff, with the
        same meaning as in :py:func:`get_upet`.
    :param rotational_average: average the outputs of the saved model over rotations,
        with the same options as :py:class:`upet.ase.UPETCalculator`.
    """
    if checkpoint_path is None and model is not None:
        size, version = upet_resolve_model(model, size, str(version or "latest"))

    exported_model = _get_upet_exported_atomistic_model(
        model=model,
        size=size,
        version=version,
        checkpoint_path=checkpoint_path,
        num_neighbors=num_neighbors,
    )
    if rotational_average:
        exported_model = symmetrize_model(exported_model, rotational_average)

    if output is None:
        if checkpoint_path is not None:
            model, size, version = parse_checkpoint_filename(str(checkpoint_path))
        name = f"{model}-{size}-v{version}" if model else "model"
        if num_neighbors is not None:
            name += f"-{num_neighbors}neighbors"
        if rotational_average:
            name += "-symmetrized"
        output = f"{name}.pt"

    exported_model.to("cpu").save(output)
    logging.info(f"Saved UPET model to {output}")


def list_upet(
    *,
    model: Optional[str] = None,
    size: Optional[str] = None,
    print_summary: bool = True,
) -> List[dict]:
    """List available UPET models, sizes, and versions.

    When called without arguments, returns all available model/size/version
    combinations. When ``model`` is given, filters to that model. When both
    ``model`` and ``size`` are given, filters to that specific combination.

    :param model: Base model name (e.g., "pet-mad", "pet-omat"). If ``None``,
        lists all available models.
    :param size: Model size (e.g., "s", "m", "l"). If ``None`` and ``model`` is
        given, lists all sizes for that model.
    :param print_summary: Whether to print a human-readable summary to stdout.
        Defaults to ``True``.
    :return: A list of dictionaries, each with keys ``"model"``, ``"size"``,
        and ``"version"``.
    """
    if model is None:
        models = get_available_models()
    else:
        models = [model]

    result = []
    for m in models:
        if size is None:
            sizes = get_sizes_for_model(m)
        else:
            sizes = [size]
        for s in sizes:
            for v in get_versions_for_model(m, s):
                result.append({"model": m, "size": s, "version": str(v)})

    if print_summary:
        if not result:
            print("No UPET models found.")
        else:
            print("Available UPET models:")
            for entry in result:
                print(f"  - {entry['model']}-{entry['size']} v{entry['version']}")

    return result
