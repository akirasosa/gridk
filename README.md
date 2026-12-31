# gridk

Fast exact exchange for PySCF on CPUs.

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
The Coulomb matrix still comes from PySCF (integral-direct density fitting).

## Install

A C and a C++17 compiler are needed.

    pip install .

On x86-64 the AVX-512, AVX2 and portable kernels are all built, and the best one
for the machine is chosen at run time. `gridk.isa()` tells which one is in use.

On macOS, install PySCF 2.15.0 first (`pip install pyscf==2.15.0`). At the time
of writing, 2.15.1 has no wheel for macOS.

## Options

`cosx(mf, level=1, auxbasis=None, tol=1e-9)`

- `level`: PySCF's SGX grid level, 0 (coarse) to 4.
- `tol`: contributions to K below this size are skipped. Large molecules with
  diffuse functions need the default: at 1e-7 the noise in the orbital gradient
  can stop the SCF from converging.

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

In a whole B3LYP calculation with 144 atoms, one Fock build spends about 46 s in
K and 133 s in PySCF's J.

The kernels need about two thirds of the time of the best public ones that were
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
- A range-separated functional needs one pass over the grid, not two.

## Limits

- Real, symmetric density matrices. Others, such as those of TDDFT, fall back
  to PySCF.
- Angular momentum up to g.
- For small molecules (up to about 20 atoms with def2-TZVPD), density fitting
  is faster if it fits in memory.
- Analytic gradients use PySCF's code.

## Tests

    pip install pytest
    python setup.py build_ext --inplace
    pytest

Integrals are compared with libcint for every operator and every instruction set
of the machine. SCF energies are compared with PySCF. `tests/test_exact.py` runs
the generated C statements in rational arithmetic against a textbook recurrence.

## References

- F. Neese et al., Chem. Phys. 356, 98 (2009): COSX.
- H. Laqua, T. H. Thompson, J. Kussmann, C. Ochsenfeld, J. Chem. Theory Comput. 16, 1456 (2020): sn-LinK.
- R. Izsák, F. Neese, J. Chem. Phys. 135, 144105 (2011): overlap fitting.
- S. Obara, A. Saika, J. Chem. Phys. 84, 3963 (1986).
