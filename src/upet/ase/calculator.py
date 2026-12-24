import warnings
from pathlib import Path
from typing import Any, Dict, List, Literal, Mapping, Optional, Union

import ase.calculators.calculator
import metatensor.torch as mts
import numpy as np
import torch
from ase import Atoms
from metatensor.torch import Labels, TensorBlock, TensorMap
from metatomic.torch import ModelOutput, System
from metatomic_ase import MetatomicCalculator

from .._models import (
    get_upet,
    parse_checkpoint_filename,
    symmetrize_model,
    upet_resolve_model,
)
from .._version import (
    UPET_AVAILABLE_MODELS,
)
from ._uncertainty import (
    UQ_ERROR_MSG,
    UQ_GRAD_ERROR_MSG,
    UQ_NC_ERROR_MSG,
    UQ_NC_STRESS_NAN_ERROR_MSG,
    run_direct_uq,
    run_gradient_ensemble_uq,
    stress_ensemble_to_voigt,
)


BASE_QUANTITIES = (
    "energy",
    "non_conservative_force",
    "non_conservative_stress",
)

STR_TO_DTYPE = {
    "float32": torch.float32,
    "float64": torch.float64,
}
DTYPE_TO_STR = {
    torch.float32: "float32",
    torch.float64: "float64",
}


class UPETCalculator(ase.calculators.calculator.Calculator):
    """
    ASE Calculator for universal MLIPs based on the PET architecture.
    """

    def __init__(
        self,
        model: Optional[str] = None,
        version: Optional[str] = "latest",
        dtype: Optional[torch.dtype] = None,
        checkpoint_path: Optional[Union[str, Path]] = None,
        variants: Optional[Dict[str, Optional[str]]] = None,
        rotational_average_order: Optional[int] = None,
        rotational_average_batch_size: Optional[int] = None,
        *,
        rotational_average: Union[bool, Mapping[str, Any]] = False,
        num_neighbors: Optional[int] = None,
        device: Optional[str] = None,
        non_conservative: Union[bool, Literal["forces", "stress"]] = False,
        do_gradients_with_energy: bool = True,
        uncertainty_threshold: Optional[float] = 0.1,
        check_consistency: bool = False,
    ):
        """
        :param model: PET-MLIP model to use. Required when not using checkpoint_path.
            Can be one of the following:

            - "pet-mad-xs": PET-MAD model (size "xs", materials, surfaces and
              molecules, r2SCAN; versions 2.0.0, 1.6.0 and 1.5.0)
            - "pet-mad-s": PET-MAD model (size "s", materials, surfaces and
              molecules, r2SCAN; versions 2.0.0, 1.6.0 and 1.5.0)
            - "pet-mad-m": PET-MAD model (size "m", materials, surfaces and
              molecules, r2SCAN; versions 2.0.0 and 1.6.0)
            - "pet-omat-xs": PET-OMat model (size "xs", materials, PBE)
            - "pet-omat-s": PET-OMat model (size "s", materials, PBE)
            - "pet-omat-m": PET-OMat model (size "m", materials, PBE)
            - "pet-omat-l": PET-OMat model (size "l", materials, PBE)
            - "pet-omat-xl": PET-OMat model (size "xl", materials, PBE)
            - "pet-oam-l": PET-OAM model (size "l", materials,
              Materials-Project-consistent PBE)
            - "pet-oam-xl": PET-OAM model (size "xl", materials,
              Materials-Project-consistent PBE)
            - "pet-omatpes-l": PET-OMATPES model (size "l", materials, r2SCAN)
            - "pet-spice-s": PET-SPICE model (size "s", molecules, ωB97M-D3)
            - "pet-spice-l": PET-SPICE model (size "l", molecules, ωB97M-D3)
            - "pet-omol-s": PET-OMol model (size "s", molecules, ωB97M-V)
            - "pet-omol-m": PET-OMol model (size "m", molecules, ωB97M-V)
            - "pet-omol-l": PET-OMol model (size "l", molecules, ωB97M-V)
            - "pet-mols-s": PET-MOLS model (size "s", organic molecular crystals,
              PBE0+MBD)
        :param version: version of the model to use. Defaults to the latest stable
            version, which is 2.0.0 for the PET-MAD models.

            Deprecated model versions:

            - "pet-mad-s-v1.0.2": PET-MAD-1 model (size "s", materials and molecules,
              PBEsol)
            - "pet-omad-xs-v1.0.0": PET-OMAD model (size "xs", materials and molecules,
              PBEsol)
            - "pet-omad-s-v1.0.0": PET-OMAD model (size "s", materials and molecules,
              PBEsol)
            - "pet-omad-l-v0.1.0": PET-OMAD model (size "l", materials and molecules,
              PBEsol)
        :param dtype: dtype to use for the calculations. If `None`, we will use the
            default dtype.
        :param checkpoint_path: path to a checkpoint file to load the model from.
            If the filename follows standard naming (e.g., "pet-mad-s-v1.0.2.ckpt"),
            model/size/version are extracted automatically, and the `model`, `size`, and
            `version` parameters are ignored.
        :param variants: dictionary specifying which variant to use for each output.
            This option allows to choose the evaluation head when multiple variants
            are available for a given output. For example, if both ``energy/pbe`` and
            ``energy/r2scan`` variants are available for ``energy`` target, one can
            select which one to use by setting the ``variants`` parameter to
            ``{"energy": "r2scan"}``. If ``energy`` is set to a variant also the
            uncertainty and non-conservative outputs will be taken from this variant.
            If not provided, the default variant for each output will be used
            (for example: ``energy`` with no variant specification).
        :param rotational_average: average the predictions of the model over rotations
            and inversion, with :py:class:`metatomic.torch.o3.SymmetrizedModel`.
            ``True`` uses a grid of degree 5, and a dictionary is forwarded as keyword
            arguments to :py:meth:`~metatomic.torch.o3.SymmetrizedModel.wrap`. See
            :ref:`ase-rotational-averaging`.
        :param rotational_average_order: deprecated, use
            ``rotational_average={"max_angular_momentum_grid": 2 * order}`` instead.
        :param rotational_average_batch_size: deprecated, use
            ``rotational_average={"batch_size": batch_size}`` instead.
        :param num_neighbors: target number of neighbors of the adaptive cutoff.
            Only available for models trained with a variable number of neighbors,
            and must be within the range the model was trained with (the
            ``variable_num_neighbors_adaptive`` hyper-parameter). If ``None``, the
            default of the model is used. See :ref:`ase-num-neighbors`.
        :param device: torch device to use for the calculation. If `None`, we will try
            the options in the model's `supported_device` in order.
        :param non_conservative: whether to use the non-conservative regime of forces
            and / or stresses prediction. Available options are:

            - False: use the conservative regime (default)
            - True: use the non-conservative regime for both forces and stresses
            - "forces": use the non-conservative regime for forces only
            - "stress": use the non-conservative regime for stresses only

            Defaults to False. Available for all models, except:

            - PET-MAD models with version < 1.1.0
            - PET-SPICE models
            - PET-MOLS models
        :param do_gradients_with_energy: By default, energy requests also compute
            and cache forces and stress. Set to ``False`` for energy-only workloads.
            Requesting forces or stress later will require another evaluation.
        :param uncertainty_threshold: threshold for the atomic energy uncertainty in
            eV. The calculator warns whenever the predicted atomic energy uncertainty
            exceeds this value, which is a useful signal that the structure is far
            from the training distribution. Only used for models that support atomic
            uncertainty estimation (see :ref:`models`). Defaults to 0.1 eV; set it to
            ``None`` to disable the check.
        :param check_consistency: whether internal consistency checks should be
            performed. Mainly for developers, defaults to False.
        """
        super().__init__()

        if rotational_average_order is not None:
            # twice the order, to integrate the square of the response of the model
            rotational_average = {
                "max_angular_momentum_grid": 2 * rotational_average_order,
                "batch_size": rotational_average_batch_size or 32,
            }
            warnings.warn(
                "`rotational_average_order` and `rotational_average_batch_size` are "
                f"deprecated, use `rotational_average={rotational_average}` instead",
                DeprecationWarning,
                stacklevel=2,
            )

        # Branch 1: Loading from a local checkpoint
        if checkpoint_path is not None:
            model_name, size, version = parse_checkpoint_filename(str(checkpoint_path))
        # Branch 2: Loading from HuggingFace
        else:
            if model is None:
                raise ValueError(
                    "'model' parameter is required when not using checkpoint_path"
                )

            if model.lower() not in UPET_AVAILABLE_MODELS:
                raise ValueError(
                    f"Model {model} is not available. Please select one of the "
                    f"following: {UPET_AVAILABLE_MODELS}"
                )

            model_name, size = model.rsplit("-", 1)
            size, version = upet_resolve_model(
                model_name,
                requested_size=size,
                requested_version=version if version != "latest" else None,
            )

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)

            loaded_model = get_upet(
                model=model_name,
                size=size,
                version=version,
                checkpoint_path=checkpoint_path,
                num_neighbors=num_neighbors,
            )
            if rotational_average:
                loaded_model.module = _NetForceRemover(loaded_model.module)
                loaded_model = symmetrize_model(loaded_model, rotational_average)

            # get_upet only scripts the inner model
            # also run code in AtomisticModel as TorchScript
            loaded_model = torch.jit.script(loaded_model)

        model_outputs = loaded_model.capabilities().outputs
        self._model_outputs = model_outputs
        selected_variant = None if variants is None else variants.get("energy")
        variant_prefix = "mtt::aux::" if selected_variant else ""
        variant_postfix = f"/{selected_variant}" if selected_variant else ""

        quantity_keys = {}
        for quantity in BASE_QUANTITIES:
            quantity_key = f"{quantity}{variant_postfix}"
            # metatrain names the uncertainty and ensemble outputs of any target
            # other than a plain "energy" with an "mtt::aux::" prefix
            prefix = "mtt::aux::" if quantity != "energy" else variant_prefix
            uncertainty_key = f"{prefix}{quantity}{variant_postfix}_uncertainty"
            ensemble_key = f"{prefix}{quantity}{variant_postfix}_ensemble"
            quantity_keys[quantity] = {
                "quantity": quantity_key,
                "uncertainty": uncertainty_key,
                "ensemble": ensemble_key,
            }

        self._quantity_keys = quantity_keys
        self._nan_nc_stress_uncertainty = (
            model_name == "pet-mad" and str(version) == "1.6.0"
        )

        if non_conservative:
            requested_nc_quantities = (
                ("forces", "stress")
                if non_conservative is True
                else (non_conservative,)
            )
            for nc_quantity in requested_nc_quantities:
                nc_quantity = "force" if nc_quantity == "forces" else nc_quantity
                nc_quantity_key = quantity_keys[f"non_conservative_{nc_quantity}"][
                    "quantity"
                ]
                if nc_quantity_key not in model_outputs:
                    raise NotImplementedError(
                        f"`non-conservative={non_conservative}` option is not "
                        f"available for the model {model} v{version}, and a target "
                        f"variant `{selected_variant or 'energy'}`. Please choose "
                        f"another `non-conservative` option, use another target "
                        "variant, switch to a conservative regime or choose "
                        "another model."
                    )

        if dtype is not None:
            if isinstance(dtype, str):
                assert dtype in STR_TO_DTYPE, f"Invalid dtype: {dtype}"
                dtype = STR_TO_DTYPE[dtype]
            loaded_model._capabilities.dtype = DTYPE_TO_STR[dtype]
            loaded_model = loaded_model.to(dtype=dtype, device=device)

        if rotational_average:
            # `SymmetrizedModel` gives this warning on every evaluation. Only ignore it
            # once: changing the filters on every evaluation would make Python repeat
            # all the other warnings, such as the one of `uncertainty_threshold`.
            warnings.filterwarnings(
                "ignore",
                message="SymmetrizedModel is running in float32",
                category=UserWarning,
            )

        if variants is not None:
            # metatrain only gives the standard name to the uncertainty of the default
            # energy, so use this one for `uncertainty_threshold`
            variants = {"energy_uncertainty": None, **variants}

        # these outputs only exist for averaged models, with more than one orientation
        self._rotational_variances = {}
        variance_requests = {}
        for name, quantity, sample_kind in (
            ("energy", "energy", "system"),
            ("forces", "non_conservative_force", "atom"),
            ("stress", "non_conservative_stress", "system"),
        ):
            key = "o3::variance::" + quantity_keys[quantity]["quantity"]
            used = name == "energy" or non_conservative in (True, name)
            if used and key in model_outputs:
                self._rotational_variances[name] = key
                variance_requests[key] = ModelOutput(sample_kind=sample_kind)

        self.calculator = MetatomicCalculator(
            loaded_model,
            additional_outputs=variance_requests,
            extensions_directory=None,
            check_consistency=check_consistency,
            device=device,
            variants=variants,
            non_conservative=non_conservative,
            do_gradients_with_energy=do_gradients_with_energy,
            uncertainty_threshold=uncertainty_threshold,
        )
        self.implemented_properties = self.calculator.implemented_properties

        # The ensembles used for the forces and stress uncertainties are not averaged.
        # This would differentiate every member of the energy ensemble for every
        # rotation, and remove most of the spread of the non-conservative ones, whose
        # members are not equivariant.
        self._unaveraged_suffix = "/unsymmetrized" if rotational_average else ""

    def check_state(self, atoms: Atoms, tol: float = 1e-15) -> List[str]:
        """
        Detect system changes with the check of the underlying
        :py:class:`metatomic_ase.MetatomicCalculator`, which also tracks the
        ``atoms.info`` entries used as model inputs (such as ``charge`` and ``spin``).
        """
        return self.calculator.check_state(atoms, tol=tol)

    def calculate(
        self, atoms: Atoms, properties: List[str], system_changes: List[str]
    ) -> None:
        """
        Compute some ``properties`` with this calculator, and return them in the format
        expected by ASE.

        This is not intended to be called directly by users, but to be an implementation
        detail of ``atoms.get_energy()`` and related functions. See
        :py:meth:`ase.calculators.calculator.Calculator.calculate` for more information.

        If the ``rotational_average`` parameter is set during initialization, the
        predictions are averaged over rotations by the model itself, and their standard
        deviations over the rotations are stored in ``results`` with a ``_rot_std``
        suffix.
        """

        super().calculate(
            atoms=atoms,
            properties=properties,
            system_changes=system_changes,
        )

        # Reset the wrapped calculator using ASE's standard .reset() call so that it
        # only holds results for the current call, and copy them into our own dict
        # (which ASE resets on system changes). This avoids stale results leaking
        # across structures.
        self.calculator.reset()
        per_atom_energies = self._rotational_variances and "energies" in properties
        if per_atom_energies:
            # they can not be evaluated together with the variance of the total energy
            properties = [p for p in properties if p != "energies"] + ["energy"]
        self.calculator.calculate(atoms, properties, system_changes)
        self.results.update(self.calculator.results)
        if per_atom_energies:
            energy = self._quantity_keys["energy"]["quantity"]
            variance = self._rotational_variances["energy"]
            request = ModelOutput(sample_kind="atom")
            outputs = self.calculator.run_model(
                atoms, {energy: request, variance: request}
            )
            energies = outputs[energy].block().values.detach().cpu().double()
            self.results["energies"] = energies.numpy().reshape(-1)
            self.results["energies_rot_std"] = _rotational_std(outputs[variance])

        for name, key in self._rotational_variances.items():
            std = _rotational_std(self.calculator.additional_outputs[key])
            self.results[f"{name}_rot_std"] = std if name == "forces" else std.item()

    @property
    def supports_uncertainty(self) -> bool:
        """Whether the calculator supports uncertainty quantification."""
        return self.calculator._calculate_uncertainty

    def _resolve_atoms(self, atoms: Optional[Atoms]) -> Atoms:
        """Fall back to the last calculated atoms when none are given."""
        if atoms is not None:
            return atoms
        if self.atoms is None:
            raise ValueError(
                "No `atoms` provided and no previously calculated atoms found."
            )
        return self.atoms

    def get_energy_uncertainty(
        self, atoms: Optional[Atoms] = None, per_atom: bool = False
    ) -> np.ndarray:
        """
        Calculate the energy uncertainty for a given :py:class:`ase.Atoms` object.
        When the calculator averages over rotations, so is the uncertainty.

        :param atoms: ASE atoms object. If ``None``, the last calculated atoms will be
            used.
        :param per_atom: Whether to return the energy uncertainty per atom.
        :return: Energy uncertainty in numpy.ndarray format.
        """
        key = self._quantity_keys["energy"]["uncertainty"]
        if key not in self._model_outputs:
            raise NotImplementedError(UQ_ERROR_MSG.format(key="Energy uncertainty"))
        return run_direct_uq(
            calculator=self.calculator,
            atoms=self._resolve_atoms(atoms),
            key=key,
            per_atom=per_atom,
        )

    def get_energy_ensemble(
        self, atoms: Optional[Atoms] = None, per_atom: bool = False
    ) -> np.ndarray:
        """
        Calculate the energy ensemble for a given :py:class:`ase.Atoms` object.
        When the calculator averages over rotations, so is every member of the
        ensemble.

        :param atoms: ASE atoms object. If ``None``, the last calculated atoms will be
            used.
        :param per_atom: Whether to return the energies per atom.
        :return: Energy ensemble in numpy.ndarray format.
        """
        key = self._quantity_keys["energy"]["ensemble"]
        if key not in self._model_outputs:
            raise NotImplementedError(UQ_ERROR_MSG.format(key="Energy ensemble"))
        return run_direct_uq(
            calculator=self.calculator,
            atoms=self._resolve_atoms(atoms),
            key=key,
            per_atom=per_atom,
        )

    def get_forces_uncertainty(
        self,
        atoms: Optional[Atoms] = None,
        non_conservative: Optional[bool] = None,
    ) -> np.ndarray:
        """
        Calculate the forces uncertainty for a given :py:class:`ase.Atoms` object
        through a standard deviation of the forces ensemble. Can be calculated in
        two ways: conservative or non-conservative, where the default is controlled
        by the `non_conservative` parameter of the calculator. Optionnaly, the
        non-conservative forces uncertainty can be requested explicitly for faster
        evaluation through the ``non_conservative=True`` flag, even when the calculator
        itself is initialized in the conservative regime.
        Calculating the conservative forces uncertainty for a non-conservative forces
        calculator is not supported.

        :param atoms: ASE atoms object. If ``None``, the last calculated atoms will be
            used.
        :param non_conservative: whether to use the non-conservative regime of forces
            uncertainty calculation. If ``None``, the regime of the calculator is used.
        :return: Forces uncertainty as numpy.ndarray with shape [n_atoms, 3],
            in eV/Angstrom.
        """
        return self.get_forces_ensemble(atoms, non_conservative).std(axis=-1)

    def get_forces_ensemble(
        self,
        atoms: Optional[Atoms] = None,
        non_conservative: Optional[bool] = None,
    ) -> np.ndarray:
        """
        Calculate the forces ensemble for a given :py:class:`ase.Atoms` object.

        Can be calculated in two ways: conservative or non-conservative, where
        the default is controlled by the `non_conservative` parameter of the
        calculator. Optionnaly, the non-conservative forces ensemble can be requested
        explicitly for faster evaluation through the ``non_conservative=True`` flag,
        even when the calculator itself is initialized in the conservative regime.
        If the calculator is in the conservative regime, the non-conservative forces
        ensemble is centered on the conservative forces values, while keeping the
        non-conservative ensemble spread.
        Calculating the conservative forces ensemble for a non-conservative forces
        calculator is not supported.

        :param atoms: ASE atoms object. If ``None``, the last calculated atoms will be
            used.
        :param non_conservative: whether to use the non-conservative regime of forces
            ensemble calculation. If ``None``, the regime of the calculator is used.
        :return: Forces ensemble as numpy.ndarray with shape [n_atoms, 3, n_ensemble],
            in eV/Angstrom.
        """

        # We allow for non_conservative forces ensemble in two cases:
        # 1. The calculator was built with non_conservative=True, so the forces are
        #   non-conservative and the ensemble is requested for the same regime.
        # 2. The calculator was built with non_conservative=False, but the user
        #   explicitly requests non_conservative=True for faster evaluation.
        # Otherwise, for a conservaitve forces calculation and
        # non_conservative=False, we use the gradient ensemble forces UQ.

        calc_nc_requested = self.calculator.parameters["non_conservative"] in (
            True,
            "forces",
        )
        non_conservative = (
            calc_nc_requested if non_conservative is None else non_conservative
        )
        atoms = self._resolve_atoms(atoms)
        if non_conservative or calc_nc_requested:
            key = self._quantity_keys["non_conservative_force"]["ensemble"]
            alt_key = key.replace("non_conservative_force", "non_conservative_forces")
            if key not in self._model_outputs:
                if alt_key in self._model_outputs:
                    key = alt_key
                else:
                    raise NotImplementedError(UQ_NC_ERROR_MSG.format(key="force"))
            forces_ensemble = run_direct_uq(
                calculator=self.calculator,
                atoms=atoms,
                key=key + self._unaveraged_suffix,
                per_atom=True,
            )
            # Centering the non-conservative forces ensemble so the net force is zero,
            # similarly to how the `MetatomicCalculator` does it for non-conservative
            # forces prediction.
            forces_ensemble -= np.mean(forces_ensemble, axis=0, keepdims=True)
            if not calc_nc_requested:
                # Re-center the non-conservative ensemble on the conservative forces
                # values, while keeping the non-conservative ensemble spread
                shift = self.get_forces(atoms) - forces_ensemble.mean(axis=-1)
                forces_ensemble += shift[:, :, np.newaxis]
        else:
            key = self._quantity_keys["energy"]["ensemble"]
            if key not in self._model_outputs:
                raise NotImplementedError(
                    UQ_GRAD_ERROR_MSG.format(key="Energy ensemble")
                )
            forces_ensemble = run_gradient_ensemble_uq(
                calculator=self.calculator,
                atoms=atoms,
                key=key + self._unaveraged_suffix,
                gradients=("positions",),
            )["positions"]
        return forces_ensemble

    def get_stress_uncertainty(
        self,
        atoms: Optional[Atoms] = None,
        voigt: bool = True,
        non_conservative: Optional[bool] = None,
    ) -> np.ndarray:
        """
        Calculate the stress uncertainty for a given :py:class:`ase.Atoms` object
        through a standard deviation of the stress ensemble.

        Can be calculated in two ways: conservative or non-conservative, where the
        default is controlled by the `non_conservative` parameter of the calculator.
        Optionnaly, the non-conservative stress uncertainty can be requested explicitly
        for faster evaluation through the ``non_conservative=True`` flag, even when the
        calculator itself is initialized in the conservative regime.
        Calculating the conservative stress uncertainty for a non-conservative stress
        calculator is not supported.

        :param atoms: ASE atoms object. If ``None``, the last calculated atoms will be
            used.
        :param non_conservative: whether to use the non-conservative regime of stress
            uncertainty calculation. If ``None``, the regime of the calculator is used.
        :return: Stress uncertainty as numpy.ndarray with shape [6,] if ``voigt=True``
            or [3, 3] if ``voigt=False``, in eV/Angstrom^3.
        """
        return self.get_stress_ensemble(
            atoms, voigt=voigt, non_conservative=non_conservative
        ).std(axis=-1)

    def get_stress_ensemble(
        self,
        atoms: Optional[Atoms] = None,
        voigt: bool = True,
        non_conservative: Optional[bool] = None,
    ) -> np.ndarray:
        """
        Calculate the stress ensemble for a given :py:class:`ase.Atoms` object.

        Can be calculated in two ways: conservative or non-conservative, where the
        default is controlled by the `non_conservative` parameter of the calculator.
        Optionnaly, the non-conservative stress ensemble can be requested explicitly
        for faster evaluation through the ``non_conservative=True`` flag, even when the
        calculator itself is initialized in the conservative regime.
        Calculating the conservative stress uncertainty for a non-conservative stress
        calculator is not supported.

        :param atoms: ASE atoms object. If ``None``, the last calculated atoms will be
            used.
        :param non_conservative: whether to use the non-conservative regime of stress
            ensemble calculation. If ``None``, the regime of the calculator is used.
        :return: Stress uncertainty as numpy.ndarray with shape [6, n_ensemble] if
            ``voigt=True`` or [3, 3, n_ensemble] if ``voigt=False``, in eV/Angstrom^3.
        """
        calc_nc_requested = self.calculator.parameters["non_conservative"] in (
            True,
            "stress",
        )
        non_conservative = (
            calc_nc_requested if non_conservative is None else non_conservative
        )
        if non_conservative or calc_nc_requested:
            if self._nan_nc_stress_uncertainty:
                raise NotImplementedError(UQ_NC_STRESS_NAN_ERROR_MSG)
            key = self._quantity_keys["non_conservative_stress"]["ensemble"]
            if key not in self._model_outputs:
                raise NotImplementedError(UQ_NC_ERROR_MSG.format(key="stress"))
            stress_ensemble = run_direct_uq(
                calculator=self.calculator,
                atoms=self._resolve_atoms(atoms),
                key=key + self._unaveraged_suffix,
                per_atom=False,
            )
        else:
            key = self._quantity_keys["energy"]["ensemble"]
            if key not in self._model_outputs:
                raise NotImplementedError(
                    UQ_GRAD_ERROR_MSG.format(key="Energy ensemble")
                )
            stress_ensemble = run_gradient_ensemble_uq(
                calculator=self.calculator,
                atoms=self._resolve_atoms(atoms),
                key=key + self._unaveraged_suffix,
                gradients=("strain",),
            )["strain"]

        if voigt:
            stress_ensemble = stress_ensemble_to_voigt(stress_ensemble)
        return stress_ensemble


def _rotational_std(variance: TensorMap) -> np.ndarray:
    """Root mean square over the Cartesian components of the standard deviation over
    rotations, to be comparable to an RMSE. This is the equivariance error of
    https://arxiv.org/abs/2603.24638 over the square root of the number of components.
    """
    # one block for each irreducible part, already averaged over its components
    sizes = [2 * int(key["o3_lambda"]) + 1 for key in variance.keys]
    parts = [n * variance.block(i).values for i, n in enumerate(sizes)]
    mean = torch.stack(parts).sum(dim=0) / sum(sizes)
    return mean.clamp(min=0.0).sqrt().detach().cpu().double().numpy().reshape(-1)


class _NetForceRemover(torch.nn.Module):
    """Remove the net force from the non-conservative forces before averaging them.

    ``MetatomicCalculator`` only does it afterwards, which would leave the net force in
    the variance of the forces.
    """

    def __init__(self, module: torch.nn.Module):
        super().__init__()
        self.module = module

    def forward(
        self,
        systems: List[System],
        outputs: Dict[str, ModelOutput],
        selected_atoms: Optional[Labels] = None,
    ) -> Dict[str, TensorMap]:
        results: Dict[str, TensorMap] = self.module(systems, outputs, selected_atoms)
        for name in list(results.keys()):
            if name.split("/")[0] != "non_conservative_force":
                continue
            block = results[name].block()
            system = block.samples.column("system").to(torch.long)
            mean = mts.mean_over_samples(results[name], "atom").block().values
            block = TensorBlock(
                block.values - mean[system],
                block.samples,
                block.components,
                block.properties,
            )
            results[name] = TensorMap(results[name].keys, [block])
        return results
