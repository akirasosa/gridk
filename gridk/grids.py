"""Quadrature grids for K, chosen for the seminumerical exchange of gridk."""
from typing import NamedTuple

import numpy as np
from pyscf import gto, lib
from pyscf.dft import gen_grid, radi
from pyscf.sgx.sgx_jk import SGX_RAD_GRIDS

# The rows below are those of the periodic table. Atoms from the 3rd row on have the same regions.
_ROWS = 2, 10, 18, 36, 54, 86
# Edges of the regions in which the number of angular points changes, as multiples of the atomic radius (PySCF's).
_EDGES = (.25, .5, 1., 4.5), (1/6, .5, .9, 3.5), (.1, .4, .8, 2.5)


class _Grid(NamedTuple):
    shells: tuple   # radial shells for each row
    angular: tuple  # angular points in each region, for each row; the last entry holds for the rows after it
    scale: tuple | None = None  # radius in the map of the shells, as a multiple of the atomic one; None: PySCF's map


_GRIDS = {
    # About 160 points per atom for the coarse steps of an SCF. The errors of K are large, 1 mHartree per atom in organic
    # molecules and 9 in KBr, but K changes with the density nearly as on fine grids.
    # 6 points at the nucleus integrate products of two p functions, but not of two d functions, which need 14. With 6, the
    # first correction in atoms with filled d shells was so far off that ZnS took 18 steps instead of 11 (def2-TZVP, 1e-6).
    -1: _Grid((8, 12, 15, 18, 21, 24, 27), ((6, 14, 26, 26, 14),)*3+((14, 14, 26, 26, 14),)),
    # About as many points as PySCF's level 1. Shells closer to the nuclei and more angular points at the valence shell make
    # the error about a quarter of that, in molecules that were not used to choose the numbers.
    1: _Grid((17, 25, 35, 45),
             ((14, 26, 50, 110, 86), (14, 26, 50, 146, 110), (14, 26, 50, 146, 110), (14, 26, 50, 194, 110)),
             (1.2, .7, .5, .4)),
}
# The elements for which level 1 was tested: H, B to F, Si to Cl, Se and Br. The others get PySCF's points: with the numbers
# above the error was twice as large for NaCl and CsF.
_TESTED = 1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 34, 35


def own(level):
    """Whether the grid of this level is gridk's, and not PySCF's."""
    return level in _GRIDS


def _row(charge):
    return sum(charge > z for z in _ROWS)


def _own_points(charge, level):
    return level < 0 or charge in _TESTED


def _shells(level):
    """Radii and weights by the map of Treutler and Ahlrichs, with other radii of the atoms."""
    scale = _GRIDS[level].scale

    def shells(n, charge, *args, **kwargs):
        if not scale or not _own_points(charge, level):
            return radi.treutler_ahlrichs(n, charge, *args, **kwargs)
        a = scale[_row(charge)]*radi.BRAGG_RADII[charge]/np.log(2)
        angle = np.arange(n, 0, -1)*np.pi/(n+1)
        x = np.cos(angle)
        far, log = a*(1+x)**.6, np.log((1-x)/2)
        return -far*log, np.pi/(n+1)*np.sin(angle)*far*(1/(1-x)-.6/(1+x)*log)
    return shells


def _angular(level):
    """Function for PySCF with the number of angular points at each radius."""
    table = _GRIDS[level].angular

    def angular(charge, r, most):
        if not _own_points(charge, level):
            return gen_grid.sgx_prune(charge, r, most)
        edges = np.multiply(_EDGES[min(_row(charge), 2)], radi.BRAGG_RADII[charge])
        return np.array(table[min(_row(charge), len(table)-1)])[np.searchsorted(edges, r)]
    return angular


def exchange_grids(mol, level, threshold=1e-10):
    """PySCF's Grids object with the points for K. Points where no basis function times the weight exceeds threshold are
    left out."""
    grids = gen_grid.Grids(mol)
    grids.verbose, grids.becke_scheme = mol.verbose, gen_grid.becke_lko
    grids.radi_method, grids.prune = _shells(level), _angular(level)
    for symbol in {mol.atom_symbol(i) for i in range(mol.natm)}:
        charge = gto.charge(gto.mole._std_symbol_without_ghost(symbol))
        shells = _GRIDS[level].shells if _own_points(charge, level) else SGX_RAD_GRIDS[level]
        # the second number only matters for PySCF's choice of the angular points
        grids.atom_grid[symbol] = shells[_row(charge)], gen_grid.LEBEDEV_ORDER[gen_grid.SGX_ANG_MAPPING[max(level, 0), 3]]
    grids.build()
    keep = [(abs(mol.eval_gto('GTOval', grids.coords[a:b])) * abs(grids.weights[a:b, None]) > threshold).any(axis=1)
            for a, b in lib.prange(0, len(grids.weights), 10000)]
    grids._select_grids(np.concatenate(keep))
    grids._add_padding()
    grids.non0tab = grids.screen_index = grids.make_mask(mol, grids.coords)
    return grids
