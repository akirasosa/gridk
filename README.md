# gridk

Hybrid DFT for drug-sized molecules on ordinary CPUs, as an add-on to
[PySCF](https://pyscf.org).

Range-separated hybrid functionals with large basis sets are a common choice for
drug-like molecules, and for the reference data of machine-learned force fields:
the OMol25 set uses ωB97M-V/def2-TZVPD and SPICE uses ωB97M-D3(BJ)/def2-TZVPPD.
Exact exchange makes these calculations slow. gridk computes the exchange matrix
K and the Coulomb matrix J with generated kernels, integrates the functional on
compact groups of grid points, does the same for the forces, and leaves the rest
to PySCF.

ωB97X/def2-TZVPD with gridk on 4 cores of a server CPU:

| Molecule | Atoms | Basis functions | Energy | Forces |
|---|---|---|---|---|
| Ibuprofen | 33 | 723 | 26 s | 8 s |
| Imatinib | 68 | 1651 | 2.4 min | 41 s |
| Rapamycin | 144 | 3155 | 18 min | 3.7 min |

For the energy of ibuprofen, PySCF alone takes 2.5 minutes with density fitting and 11 minutes
with its own seminumerical exchange. An Apple M1 laptop took 1.7
minutes with gridk 0.2. These runs use a coarser functional grid and a looser convergence limit
than PySCF's defaults, see [Speed](#speed). One NVIDIA GPU does the same, [see below](#on-an-nvidia-gpu).

## Use

```python
from pyscf import gto
from gridk import cosx

mol = gto.M(atom='molecule.xyz', basis='def2-tzvpd')
mf = cosx(mol.KS(xc='wb97x'))
energy = mf.kernel()
```

`cosx` takes a restricted or unrestricted Hartree-Fock or Kohn-Sham object and
returns one that is used in the same way.

Energies and forces for a set of geometries, for example to train a force field:

```python
mf = cosx(mol.KS(xc='wb97x'))
scan = mf.nuc_grad_method().as_scanner()
for xyz in geometries:                      # in Angstrom
    energy, gradient = scan(mol.set_geom_(xyz, unit='Angstrom', inplace=False))
    forces = -gradient                      # Hartree/Bohr
```

The gradient takes less time than the energy, see below.

## On an NVIDIA GPU

```python
from gridk.cuda import cosx

mf = cosx(mol.KS(xc='wb97x'))
mf.conv_tol = 1e-6
energy = mf.kernel()
gradient = mf.nuc_grad_method().kernel()
```

The whole SCF and the forces then run on one GPU. Most of the work is in single
precision, so cards that are slow in double precision are useful too.

ωB97X/def2-TZVPD with the settings of the first table, energy + forces:

| Molecule | Atoms | Basis functions | gridk, T4 | gridk, L4 | GPU4PySCF with density fitting, L4 | GPU4PySCF, L4 |
|---|---|---|---|---|---|---|
| Ibuprofen | 33 | 723 | 11 + 8 s | 8 + 8 s | 17 + 10 s | 224 + 206 s |
| Imatinib | 68 | 1651 | 56 + 26 s | 35 + 20 s | 326 + 85 s | 22 + 17 min |
| Rapamycin | 144 | 3155 | 6.0 + 1.6 min | 3.5 + 1.0 min | killed | 22 min for one cycle |
| Trp-cage | 304 | 7135 | 63 + 9.5 min | 44 + 5.4 min | not run | not run |

GPU4PySCF is version 1.9.4. With density fitting it moves the integrals that do not
fit on the GPU to the memory of the host, here 64 GB; at 144 atoms it was killed,
probably for lack of that. The energies of the three methods differ by less than
1 mHartree for the first two molecules. Both cards are slow in double precision,
of which GPU4PySCF uses more, so it should compare better on others.

The tensors of gridk took 1.7, 4.3, 11 and 17 GiB on the L4, and 10 GiB for Trp-cage
on the T4. The energy of Trp-cage on the L4 is from gridk 0.4.1, the rest from 0.4.0.
For imatinib and rapamycin the two versions are equally fast.

- It needs PyTorch (`pip install 'gridk[cuda]'`) and `nvcc` from the CUDA
  toolkit. The kernels are compiled on first use, which takes one to two minutes,
  and kept in `~/.cache/gridk`. `NVCC` and `GRIDK_CACHE` change the two paths.
- RHF, UHF, RKS and UKS with basis functions up to f and fitting functions up to
  h. All functionals of PySCF without non-local correlation work. Closed shells
  with ωB97X are fastest, because the others are evaluated by libxc on the CPU.
- Memory grows with the square of the basis size. Tables of basis functions are
  kept while there is room and computed again otherwise. `gpu_memory=12` makes
  the tables stop at 12 GiB. The matrices themselves can need more.
- `grid_response = True` needs the CPU for all of the forces if the weights of the
  grid are not those of Becke or of Laqua, Kussmann and Ochsenfeld.
- It runs on the first GPU. `CUDA_VISIBLE_DEVICES` chooses another.
- `conv_tol = 1e-6` suits a GPU. Below that, and PySCF's default is 1e-9, the last
  steps run in double precision: with 1e-8 the energy of imatinib took 332 s on
  the T4 instead of 57 s.
- `level`, `auxbasis`, `tol` and `two_grids` are the same as below.
- Dispersion corrections and effective core potentials work as in PySCF. Solvents,
  point charges, smearing, level shifts and other changes of the SCF are refused,
  before and after `cosx`. Callbacks are not called.

## Install

    uv add gridk        # or: pip install gridk

There are wheels for Linux on x86-64 and for macOS on Apple silicon. Elsewhere
the package is compiled during installation, which needs GCC 11 or newer, or
Clang, and takes a few minutes. The same holds for the development version:

    uv add git+https://github.com/akirasosa/gridk

On x86-64 the AVX-512, AVX2 and portable kernels are all built, and the best one
for the machine is chosen at run time. `gridk.isa()` tells which one is in use.

## Forces

```python
g = mf.nuc_grad_method()
g.grid_response = True   # PySCF's switch for the exchange-correlation grid
g.kernel()
```

The forces of J and K are the exact derivatives of the energies that gridk
computes, including the motion of the grid points, the derivatives of the grid
weights and that of the overlap fit. Call `mf.nuc_grad_method()`; the classes in
`pyscf.grad` do not know about gridk.
Without `grid_response = True`, the exchange-correlation part leaves out the
motion of its own grid, as in PySCF. Set it for geometry optimizations: at grid
level 1 what is left out can exceed geomeTRIC's limits for convergence, and an
optimization may then not converge.
Restricted, unrestricted and restricted open-shell objects work, also with
range separation, and so do PySCF's interfaces to geometry optimizers.
`bench/opt.py` runs a whole optimization with geomeTRIC.

## Options

`cosx(mf, level=1, auxbasis=None, tol=1e-9, two_grids=True)`

- `level`: grid level for K, 0 (coarse) to 4. Level 1 is a grid of gridk for H, B to F, Si to
  Cl, Se and Br, and PySCF's for other elements. The other levels are PySCF's.
- `auxbasis`: fitting basis for J. The default is PySCF's choice.
- `tol`: contributions to K below this size are skipped. Large molecules with
  diffuse functions need the default. At 1e-7 the noise in the orbital gradient
  can stop the SCF from converging.
- `two_grids`: take most SCF steps on coarse grids: one of about 160 points per atom for K,
  and PySCF's level 0 for the functional (only K on a GPU). The result belongs to the grids asked for, see
  [How it works](#how-it-works). If `mf` has its own convergence test, as with
  smearing, all steps use the fine grids.

`gridk.num_threads(n)` or the variable `GRIDK_NUM_THREADS` sets the number of
threads. By default it follows PySCF. The macOS wheels of PySCF have no OpenMP;
gridk then uses all cores.

`gridk.Engine(mol, coords, weights, a, b, omega).get_k(dm)` computes K on any
grid, for the operator a/r + b erf(omega r)/r.

## Accuracy

K is integrated on a grid in one index pair and analytically in the other. The
method is known as COSX or sn-LinK. J uses density fitting. On the same grid and
with the same fitting basis, energies agree with PySCF's `sgx_fit(mf, pjs=True)`
at tight screening to 1e-8 Hartree for HF, B3LYP, ωB97X, ωB97M-V, CAM-B3LYP,
HSE06 and LC-ωPBE.

The grid itself adds an error. Against analytic integrals for the same density, the
exchange energy of ωB97X/def2-TZVPD was wrong by 1.1 µHartree per atom (root mean square) in
ten molecules with H, C, N, O, F, S, Cl and Br that were not used to choose the grid. PySCF's
level 1 has as many points and an error of 4.3 µHartree, its level 2 twice as many and 0.35.

## Speed

Measured with PySCF 2.15.1 on 4 cores of a 2.1 GHz Xeon with AVX-512. One build
of J and one of K at grid level 0, def2-TZVPD:

| Molecule | Atoms | K | J | J with PySCF (density fitting, not stored) |
|---|---|---|---|---|
| Ibuprofen | 33 | 1.4 s | 0.3 s | 3.3 s |
| Erlotinib | 52 | 4.1 s | 0.9 s | |
| Imatinib | 68 | 6.4 s | 1.5 s | 24 s |
| Rapamycin | 144 | 34 s | 8.5 s | 133 s |

Level 1, the default, takes 1.6 to 1.7 times as long for K. PySCF's own
seminumerical K takes 13 s for ibuprofen at level 0 and 26 s at level 1. Times
vary by about 10% between runs.

The matrix of the ωB97X functional takes 1.2 s for ibuprofen and 3.3 s for imatinib at
PySCF's grid level 1. PySCF takes 4 s and 17 s.

Most steps of the SCF use coarse grids. gridk 0.4.1, with more points in them, took 35 s for the
energy of ibuprofen and 3.5 minutes for imatinib on the machine of the first table.

To repeat the measurements after installing gridk, run from the source folder:

    python bench/run.py k ibuprofen --level 0 --compare
    python bench/run.py j ibuprofen --compare
    python bench/run.py scf ibuprofen --forces
    python bench/run.py scf ibuprofen --with df
    python bench/run.py scf ibuprofen --with sgx

The whole calculations in the first table use grid level 1 for K, PySCF's grid
level 1 for the functional and `conv_tol=1e-6`. PySCF's own defaults for the
last two are 3 and 1e-9, which take longer. The geometries in `bench/molecules`
were built from SMILES with RDKit and relaxed with the MMFF force field. Trp-cage
is the first model of 1L2Y in the Protein Data Bank.

The measurements on a GPU are `python bench/gpu.py imatinib --forces` and
`python bench/gpu4pyscf_run.py imatinib df --force`.

## How it works

- `tools/gen.py` writes one kernel for each pair of angular momenta. The kernel
  applies the Obara-Saika recurrence and contracts with the density at once.
  Integrals are never stored. The horizontal recurrence is applied to the
  density instead of the integrals.
- With AVX-512, the tables for the Boys function and the exponential stay in
  registers.
- For J, the density of each pair of primitives is first written in Hermite
  Gaussians. A fitting function is a pure derivative of a Gaussian, so one short
  recurrence gives all the integrals that are needed. They are recomputed in
  every iteration, so memory grows only with the square of the basis size.
- Most integrals make small contributions to K. These are computed in single
  precision, with twice as many grid points per vector. What counts as small
  follows `tol` and `mf.conv_tol`, so that rounding errors do not keep the SCF from
  converging.
- A range-separated functional needs one pass over the grid, not two.
- Most SCF steps use coarse grids, with the Fock matrix
  F_coarse(D) + F_fine(D0) - F_coarse(D0). The correction is taken once when the
  coarse grids dominate the error, and again later for tight convergence. What is left
  is of second order in D - D0. The last step is on the fine grids. If it is not
  converged, the SCF goes on with a new correction.
- For the functional and its forces, points are sorted into groups of 512
  neighbours. Only the basis functions that reach a group take part, in dense
  matrix products. Nonlocal correlation (VV10) is left to PySCF.
- The forces use the same recipe with [e|0] one degree lower and higher. The
  product of the two density factors is formed first, so each force component is
  one sum over [e|0] (`tools/gen_grad.py`, `tools/gen_jgrad.py`).
- The derivative of the grid weights is computed here. That of PySCF 2.15.1 is
  slightly off for atoms about 5 bohr apart on the grids for K.
- On a GPU, each block of 128 points is one CUDA block, and each thread takes one
  point through all pairs of shells of one kind. Pairs with a large bound run in
  double precision. The kernels come from the same recurrences (`tools/gen_cuda.py`,
  `tools/gen_j_cuda.py`) and are written when the package is built.

## Limits

- Real, symmetric density matrices. Others, such as those of TDDFT, fall back
  to PySCF.
- Angular momentum up to g in the orbital basis and h in the fitting basis.
- No second-order SCF (`newton()`) and no generalised Hartree-Fock.
- Gradients with a solvent model or point charges need `cosx` first, as in
  `cosx(mf).PCM()`. There are no gradients for DFT+U.
- With Cartesian d and f functions, J falls back to PySCF.
- No forces for one-electron molecules or with a Cartesian basis (`cart=True`).
- Up to about 20 atoms, plain density fitting (`mf.density_fit()`) is faster if
  its integrals fit in memory.

## Tests

    mise run check

This builds gridk and runs pytest, in about 7 minutes on 4 cores, most of them for
the build. Without [mise](https://mise.jdx.dev): `pip install '.[test]'`, then
`pytest`.

Integrals are compared with libcint for every operator and every instruction set
of the machine, energies with PySCF, and forces with finite differences of the
energy. `tests/test_exact.py` runs the generated
statements for K in rational arithmetic against a textbook recurrence.
`tests/test_cuda.py` needs Linux and PyTorch, and runs the code for the GPU on the
CPU.

After a change in `tools/`, write the kernels again (`boys_tables.py` needs
mpmath):

    python tools/boys_tables.py src
    python tools/gen.py src/kernels.inc
    python tools/gen_j.py src/kernels_j.inc
    python tools/gen_grad.py src/kernels_grad.inc
    python tools/gen_jgrad.py src/kernels_jgrad.inc

## References

- L. E. McMurchie, E. R. Davidson, J. Comput. Phys. 26, 218 (1978): Hermite Gaussians.
- S. Obara, A. Saika, J. Chem. Phys. 84, 3963 (1986): recurrence for the integrals.
- F. Neese et al., Chem. Phys. 356, 98 (2009): COSX.
- R. Izsák, F. Neese, J. Chem. Phys. 135, 144105 (2011): overlap fitting.
- H. Laqua, T. H. Thompson, J. Kussmann, C. Ochsenfeld, J. Chem. Theory Comput. 16, 1456 (2020): sn-LinK.
- P. Eastman et al., Sci. Data 10, 11 (2023): SPICE.
- D. S. Levine et al., arXiv:2505.08762 (2025): OMol25.

gridk is distributed under the MIT license.
