# gridk

Fast Coulomb and exact-exchange matrices for PySCF on CPUs.

gridk computes the exchange matrix K of hybrid density functionals by the
seminumerical method (also known as COSX, sn-LinK or SNK): one index pair is
integrated on a grid and the other analytically. Nearly all of the time goes
into one integral, the electrostatic potential of a product of two basis
functions at a grid point. gridk replaces that integral with generated kernels.

```python
from pyscf import gto
from gridk import cosx

mol = gto.M(atom='mol.xyz', basis='def2-tzvpd')
mf = cosx(mol.KS(xc='wb97x'))
mf.kernel()
```

`cosx` accepts restricted and unrestricted Hartree-Fock and Kohn-Sham objects.
The Coulomb matrix J uses density fitting. Its three-centre integrals are
recomputed on the fly, so nothing large is stored.

## Install

A C and a C++17 compiler are needed.

    pip install .

On x86-64 the AVX-512, AVX2 and portable kernels are all built, and the best one
for the machine is chosen at run time. `gridk.isa()` tells which one is in use.

On macOS, install PySCF 2.15.0 first (`pip install pyscf==2.15.0`). At the time
of writing, 2.15.1 has no wheel for macOS.

## Forces

```python
g = mf.nuc_grad_method()
g.grid_response = True   # PySCF's switch for the exchange-correlation grid
g.kernel()
```

The forces of J and K are the exact derivatives of the energies that gridk
computes, including the motion of the grid points, the derivatives of the grid
weights and that of the overlap fit. PySCF adds the exchange-correlation part.
Without `grid_response = True`, that part leaves out the motion of its own grid.
Restricted and unrestricted Hartree-Fock and Kohn-Sham objects work, also with
range separation, and so do PySCF's interfaces to geometry optimizers.
`bench/opt.py` runs a whole optimization with geomeTRIC.

## Options

`cosx(mf, level=1, auxbasis=None, tol=1e-9)`

- `level`: PySCF's SGX grid level, 0 (coarse) to 4.
- `tol`: contributions to K below this size are skipped. Large molecules with
  diffuse functions need the default: at 1e-7 the noise in the orbital gradient
  can stop the SCF from converging.

`mf.with_df.fit` chooses how the numerical overlap is corrected: `'two-sided'`
(the default, consistent with forces), `'one-sided'` or `None`.

`gridk.num_threads(n)` or the variable `GRIDK_NUM_THREADS` sets the number of
threads. By default it follows PySCF. The macOS wheels of PySCF have no OpenMP;
gridk then uses all cores.

`gridk.Engine(mol, coords, weights, a, b, omega).get_k(dm)` works on any grid,
for the operator a/r + b erf(omega r)/r.

## Speed

One build of K, def2-TZVPD, 4 cores of a 2.1 GHz Xeon with AVX-512, PySCF 2.15,
SGX grid level 0. The occupied-orbital variant of density fitting is a faster
one written for this comparison.

| Atoms | gridk | Density fitting (PySCF) | Density fitting (occupied orbitals) |
|---|---|---|---|
| 33 | 1.6 s | 2.8 s | 1.6 s |
| 52 | 5.1 s | 29 s | 18 s |
| 68 | 8.5 s | 71 s | 42 s |
| 144 | 46 s | 963 s | 536 s |

Density-fitting times from 52 atoms up are extrapolated from a part of the
calculation and assume that the integrals (17 to 252 GB) fit in memory. PySCF's
own seminumerical K takes 13 s for the 33-atom molecule.

On an Apple M1 the K of the 33-atom molecule takes 9.8 s with one thread and
2.9 s with all eight cores (measured with `tol=1e-7`). PySCF takes 36 s there
with its one thread.

J by density fitting, same machine, basis and fitting functions:

| Atoms | gridk | PySCF |
|---|---|---|
| 20 | 0.2 s | 1.2 s |
| 33 | 0.4 s | 3.4 s |
| 68 | 2.1 s | 22 s |
| 144 | 10 s | 133 s |

A whole B3LYP calculation with 68 atoms takes 6 minutes. With 144 atoms, one
iteration takes about 51 s for K, 10 s for J and 100 s for the rest, mostly the
exchange-correlation potential, which PySCF computes.

The kernels for K need about two thirds of the time of the best public ones that were
compared, those of snk_integral_codegen, with the same grid and screening. That
code has no Boys function, so it was given the one from gridk.

## How it works

- `tools/gen.py` writes one kernel for each pair of angular momenta, up to g.
  The kernel starts from the Boys function, applies the Obara-Saika vertical
  recurrence, and contracts with the density at once. Integrals are never
  stored. The horizontal recurrence is applied to the density instead.
- A local search picks the axis that each recurrence step lowers. It minimises
  the operation count and the number of values held at once. This is worth up
  to about 12% in time; most of the gain comes from the points above and below.
- With AVX-512, the tables for the Boys function and the exponential stay in
  registers.
- For J, the density of each primitive pair is first written in Hermite
  Gaussians (a "J engine"). A fitting function is a pure derivative of a
  Gaussian, so one short recurrence gives all the integrals that are needed.
- A range-separated functional needs one pass over the grid, not two.

- The forces use the same recipe with [e|0] one degree lower and higher. The
  product of the two density factors is formed first, so each force component is
  one sum over [e|0] (`tools/gen_grad.py`, `tools/gen_jgrad.py`).
- The derivative of the weights is computed here, because that of PySCF 2.15.1 is
  slightly off for atoms about 5 bohr apart.

## Limits

- Real, symmetric density matrices. Others, such as those of TDDFT, fall back
  to PySCF.
- Angular momentum up to g in the orbital basis and h in the fitting basis.
- With Cartesian d and f functions, J falls back to PySCF.
- For small molecules (up to about 20 atoms with def2-TZVPD), density fitting
  is faster if it fits in memory.
- No forces for restricted open-shell or one-electron methods, for Cartesian d and
  f functions, or with `mf.with_df.fit = 'one-sided'`.
- For forces with a solvent model or point charges, call `cosx` first:
  `cosx(mf).PCM()`, not `cosx(mf.PCM())`. The other order is refused.

## Tests

    pip install pytest
    python setup.py build_ext --inplace
    pytest

Integrals are compared with libcint for every operator and every instruction set
of the machine. SCF energies are compared with PySCF,
and forces with finite differences of the energy. `tests/test_exact.py` runs
the generated C statements in rational arithmetic against a textbook recurrence.

## References

- L. E. McMurchie, E. R. Davidson, J. Comput. Phys. 26, 218 (1978): Hermite Gaussians.
- F. Neese et al., Chem. Phys. 356, 98 (2009): COSX.
- H. Laqua, T. H. Thompson, J. Kussmann, C. Ochsenfeld, J. Chem. Theory Comput. 16, 1456 (2020): sn-LinK.
- R. Izsák, F. Neese, J. Chem. Phys. 135, 144105 (2011): overlap fitting.
- S. Obara, A. Saika, J. Chem. Phys. 84, 3963 (1986).
