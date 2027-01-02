"""The grids for K against analytic integrals."""
import numpy as np
from pyscf import gto
from pyscf.sgx.sgx_jk import get_gridss

from gridk import Engine
from gridk.grids import exchange_grids


def test_more_accurate_than_the_grid_of_pyscf():
    mol = gto.M(atom='C 0 0 0; Br 0 0 1.93; H 1.02 0 -.35; H -.51 .89 -.35; H -.51 -.89 -.35', basis='def2-tzvp', verbose=0)
    dm = mol.RHF().get_init_guess()
    exact = np.vdot(mol.RHF().get_k(mol, dm), dm)/4
    (error, points), (error_pyscf, points_pyscf) = (
        (abs(np.vdot(Engine(mol, g.coords, g.weights).get_k(dm), dm)/4-exact), np.count_nonzero(g.weights))
        for g in (exchange_grids(mol, 1), get_gridss(mol, 1, use_opt_grids=True)))
    assert error < error_pyscf/3 and points < 1.2*points_pyscf
