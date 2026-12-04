.. _usage_ase:

ASE
===

UPET ships an ASE-compatible calculator,
:py:class:`~upet.ase.UPETCalculator`, that wraps any UPET model and
exposes the standard ASE ``get_potential_energy`` / ``get_forces`` /
``get_stress`` API. This page covers the full surface of ASE-driven
workflows: basic evaluation, loading from a local checkpoint,
non-conservative forces and stresses, uncertainty quantification,
rotational averaging, empirical dispersion corrections, electronic DOS
prediction and dataset visualization.

.. seealso::

   For runnable end-to-end ASE workflows — single-point evaluation,
   geometry optimization and MD in the NVE / NVT / NPT ensembles — see
   the :doc:`example gallery
   </generated_examples/1-ase/index>`.


Basic usage
-----------

To perform a single-structure evaluation, build an ASE ``Atoms`` object
and attach a :py:class:`~upet.ase.UPETCalculator`. The model name
is formed by combining the model family and the size, e.g. ``pet-mad-s``,
``pet-omat-l``. See :ref:`models` for the full list.

.. code-block:: python

   from upet.ase import UPETCalculator
   from ase.build import bulk

   atoms = bulk("Si", cubic=True, a=5.43, crystalstructure="diamond")
   calculator = UPETCalculator(model="pet-mad-s", version="1.6.0", device="cpu")
   atoms.calc = calculator

   energy = atoms.get_potential_energy()
   forces = atoms.get_forces()

These ASE methods are ideal for single-structure evaluations, but
inefficient when you need to run a pre-defined dataset through the model.
For efficient batched evaluation, see :ref:`usage_metatrain` and the
`README_BATCHED.md
<https://github.com/lab-cosmo/upet/blob/main/docs/README_BATCHED.md>`_
reference.

If the ``version`` argument is not specified, the latest available
version of the model is downloaded and used by default:

.. code-block:: python

   from upet.ase import UPETCalculator

   # uses the latest version of the PET-MAD-S model by default
   calculator = UPETCalculator(model="pet-mad-s", device="cpu")

You can list the available versions for any model with
:py:func:`upet.list_upet`:

.. code-block:: python

   from upet import list_upet

   list_upet(model="pet-mad", size="s")  # PET-MAD of size S
   list_upet(model="pet-mad")             # all PET-MAD sizes
   list_upet()                            # all available UPET models


Loading from a local checkpoint
-------------------------------

You can download a checkpoint from the `HuggingFace repository
<https://huggingface.co/lab-cosmo/upet>`_ directly:

.. code-block:: bash

   wget https://huggingface.co/lab-cosmo/upet/resolve/main/models/pet-mad-s-v1.6.0.ckpt

and then load the calculator from that local file (useful for fine-tuned
checkpoints or reproducibility):

.. code-block:: python

   from upet.ase import UPETCalculator

   calculator = UPETCalculator(checkpoint_path="pet-mad-s-v1.6.0.ckpt", device="cpu")


.. _ase-non-conservative:

Non-conservative (direct) forces and stresses
---------------------------------------------

By default, UPET models compute conservative forces and stresses as
derivatives of the energy via automatic differentiation. UPET models also
support the direct prediction of forces and stresses as separate targets,
which typically gives a 2–3x speedup. However, as discussed in `this
preprint <https://arxiv.org/abs/2412.11569>`_, non-conservative forces and
stresses require additional care to avoid undesired effects during
molecular dynamics.

To use non-conservative forces and stresses, set ``non_conservative=True``
when constructing the calculator:

.. code-block:: python

   from upet.ase import UPETCalculator
   from ase.build import bulk

   atoms = bulk("Si", cubic=True, a=5.43, crystalstructure="diamond")
   calculator = UPETCalculator(
       model="pet-mad-s", version="1.6.0", device="cpu", non_conservative=True
   )
   atoms.calc = calculator

   energy = atoms.get_potential_energy()   # computed as usual
   forces = atoms.get_forces()             # predicted as a separate target
   stresses = atoms.get_stress()           # predicted as a separate target

More details on making direct-force MD simulations reliable are in the
`Atomistic Cookbook
<https://atomistic-cookbook.org/examples/pet-mad-nc/pet-mad-nc.html>`_.


.. _ase-uncertainty:

Uncertainty quantification
--------------------------

UPET models can also estimate the uncertainty of the predictions through
the last-layer prediction rigidity
(`LLPR <https://doi.org/10.1088/2632-2153/ad805f>`_) method, and propagate
it to derived observables through `shallow-ensemble
<https://doi.org/10.1088/2632-2153/ad594a>`_ method.
This is important when probing the model on data that may be substantially
different from its training distribution, or when propagating uncertainty
to derived observables (phase transition temperatures, diffusion
coefficients, and so on).

.. note::

   Uncertainty quantification is only available for a subset of
   models. See :ref:`models` for the full list of models with
   uncertainty quantification enabled.

Energy uncertainty and ensemble can be obtained using the corresponding
``get_energy_uncertainty`` and ``get_energy_ensemble`` methods of the
:py:class:`~upet.calculator.UPETCalculator`:

.. code-block:: python

   from upet.ase import UPETCalculator
   from ase.build import bulk

   atoms = bulk("Si", cubic=True, a=5.43, crystalstructure="diamond")
   calculator = UPETCalculator(model="pet-mad-s", version="1.6.0", device="cpu")
   atoms.calc = calculator

   energy = atoms.get_potential_energy()
   energy_uncertainty = calculator.get_energy_uncertainty(atoms, per_atom=False)
   energy_ensemble = calculator.get_energy_ensemble(atoms, per_atom=False)

Both methods accept a ``per_atom`` flag, which controls whether the
quantity is reported per atom or for the whole system.

Forces and stresses carry the same estimates, obtained by differentiating
the energy ensemble (and additionally calculating the standard deviation
over the ensemble for getting the uncertainty):

.. code-block:: python

   forces_uncertainty = calculator.get_forces_uncertainty(atoms)
   forces_ensemble = calculator.get_forces_ensemble(atoms)
   stress_uncertainty = calculator.get_stress_uncertainty(atoms)
   stress_ensemble = calculator.get_stress_ensemble(atoms)

Models trained with non-conservative forces / stress heads also
expose their own forces / stress ensemble, which are much cheaper to evaluate,
yet can be less accurate. Non-conservative regime can be enabled by passing the
``non_conservative=True`` to the corresponding methods:
``get_forces_uncertainty(atoms, non_conservative=True)``. In this case the
uncertainty is always computed as a standard deviation over the corresponding
non-conservative ensemble. Non-conservative uncertainties and ensembles are available
for both conservative and non-conservative calculator regimes, i.e. one can combine
the conservative forces / stress evaluations with the non-conservative forces / stress
uncertainty quantification, but not vice versa.


Rotational averaging
--------------------

By design, UPET models are not exactly equivariant with respect to
rotations and inversions. The equivariance error is typically much smaller
than the overall model error, but in some cases (geometry optimization or
phonon calculations of highly symmetric structures) it can be beneficial
to enforce additional rotational averaging.

Pass a ``rotational_average_order`` to the calculator:

.. code-block:: python

   from upet.ase import UPETCalculator
   from ase.build import bulk

   atoms = bulk("Si", cubic=True, a=5.43, crystalstructure="diamond")
   calculator = UPETCalculator(
       model="pet-mad-s",
       version="1.6.0",
       device="cpu",
       rotational_average_order=3,
   )
   atoms.calc = calculator
   energy = atoms.get_potential_energy()
   forces = atoms.get_forces()
   stresses = atoms.get_stress()

Predictions are averaged over a Lebedev quadrature of the O(3) group at
the requested order (here 3). Higher orders are more accurate but
costlier.

By default, all transformed structures are evaluated in a single batch,
which can be memory-intensive for large systems. Reduce memory pressure
by setting ``rotational_average_batch_size`` to a smaller value:

.. code-block:: python

   from upet.ase import UPETCalculator

   calculator = UPETCalculator(
       model="pet-mad-s",
       version="1.6.0",
       device="cpu",
       rotational_average_order=3,
       rotational_average_batch_size=8,
   )

After the evaluation, rotational averaging error statistics are available
on the calculator's ``results`` dictionary:

.. code-block:: python

   energy_rot_std = calculator.results["energy_rot_std"]
   forces_rot_std = calculator.results["forces_rot_std"]
   stresses_rot_std = calculator.results["stresses_rot_std"]


.. _ase-dispersion:

Empirical dispersion corrections (D3)
-------------------------------------

Some checkpoints come with an optional DFT-D3(BJ) dispersion correction, which
uses the damping parameters of the functional the model was trained on (see
:ref:`models`). Request it with ``dispersion="d3"``:

.. code-block:: python

   from upet.ase import UPETCalculator

   calculator = UPETCalculator(model="pet-sol-s", dispersion="d3", device="cpu")

The correction is added to the energy, and hence to the conservative forces
and stress. The non-conservative forces and stress, and the energy, forces
and stress ensembles, do not include it, and the calculator warns about this
when it is created. The uncertainties only depend on the spread of the
ensembles, and are not affected. The same option of :py:func:`upet.get_upet`
and :py:func:`upet.save_upet` gives a corrected model for the other engines,
with the same limitations.

For the other models, wrap the model with the same DFT-D3(BJ) implementation
from ``metatomic``, :py:class:`metatomic.torch.dftd3.DFTD3`, giving the
damping parameters of the functional the model was trained on, and evaluate
it with :py:class:`metatomic_ase.MetatomicCalculator`:

.. code-block:: python

   import torch
   from metatomic.torch.dftd3 import DFTD3
   from metatomic_ase import MetatomicCalculator
   from upet import get_upet

   device = "cuda" if torch.cuda.is_available() else "cpu"

   model = get_upet(model="pet-mad", size="s", version="1.6.0")
   # r2SCAN-D3(BJ) damping parameters, in atomic units
   r2scan_d3bj = {"a1": 0.49484001, "a2": 5.73083694, "s8": 0.78981345}
   model = DFTD3.wrap(model, damping_params={"energy": r2scan_d3bj})

   atoms.calc = MetatomicCalculator(model, device=device)

The damping parameters of other functionals are listed in the `parameter table
of simple-dftd3
<https://github.com/dftd3/simple-dftd3/blob/main/assets/parameters.toml>`_.
The dispersion cutoff defaults to 50 Bohr (about 26.5 Å), and can be lowered
with the ``cutoff`` argument of ``DFTD3.wrap`` to make the evaluation cheaper.
Only the energy, and hence the conservative forces and stress, is corrected.


.. _ase-pet-mad-dos:

DOS, Fermi levels and bandgaps (PET-MAD-DOS)
--------------------------------------------

The UPET package also exposes the **PET-MAD-DOS** model for predicting
electronic density of states of materials, their Fermi levels and
bandgaps, via :py:class:`~upet.ase.dos.PETMADDOSCalculator`:

.. code-block:: python

   from ase.build import bulk
   from upet.ase.dos import PETMADDOSCalculator

   atoms = bulk("Si", cubic=True, a=5.43, crystalstructure="diamond")
   pet_mad_dos_calculator = PETMADDOSCalculator(version="latest", device="cpu")

   results = pet_mad_dos_calculator.calculate(atoms)
   print (f"The keys in results is: {results.keys()}")

Per-atom DOS and batched evaluation on a list of structures are also
supported:

.. code-block:: python

   # per-atom DOS
   results = pet_mad_dos_calculator.calculate(
      atoms,
      properties=["dos_raw_per_atom"]
   )

   # multiple structures
   atoms_1 = bulk("Si", cubic=True, a=5.43, crystalstructure="diamond")
   atoms_2 = bulk("C", cubic=True, a=3.55, crystalstructure="diamond")
   results = pet_mad_dos_calculator.calculate([atoms_1, atoms_2])

Additionally, a denoising algorithm is available to mitigate unphysical oscillations
in the raw predicted DOS. The denoised DOS is non-negative and smoother compared to the
raw DOS. As the denoising algorithm is applied on the DOS of the system, the per atom
DOS is not supported when denoising is turned on.:

.. code-block:: python

   denoised_dos = results['dos_denoised']


Bandgap and Fermi level predictions are available via a dedicated CNN model
to predict these quantities directly from the predicted DOS.

.. code-block:: python

   bandgap = results['bandgap']
   fermi_level = results['efermi']


Dataset visualization with the PET-MAD featurizer
-------------------------------------------------

You can use the last-layer features of the PET-MAD model, together with a
pre-trained sketch-map dimensionality reduction, to obtain 2D and 3D
representations of a dataset (e.g. to identify structural or chemical
motifs). It can be used as a stand-alone feature builder or combined with
the `chemiscope viewer <https://chemiscope.org>`_ for interactive
visualization.

.. code-block:: python

   import ase.io
   import chemiscope
   from upet.ase.explore import PETMADFeaturizer

   featurizer = PETMADFeaturizer(version="latest")

   # Load structures
   frames = ase.io.read("dataset.xyz", ":")

   # Compute features only
   features = featurizer(frames, None)

   # Or create an interactive Jupyter visualization
   chemiscope.explore(frames, featurize=featurizer)
