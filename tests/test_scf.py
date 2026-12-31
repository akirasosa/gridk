"""SCF energies against PySCF's own seminumerical exchange on the same grid."""
import numpy as np
import pytest
from pyscf import dft, gto, scf

from gridk import cosx

XYZ = 'C 0 .4 0; O 1.2 .2 0; N -.95 -.55 0; H -.4 1.44 0; H -.7 -1.5 0; H -1.95 -.4 0'


def pyscf_sgx(mf, level):
    mf = mf.COSX()
    mf.with_df.grids_level_i = mf.with_df.grids_level_f = level
    mf.with_df.dfj, mf.with_df.optk = True, False
    return mf


@pytest.mark.parametrize('xc', ['HF', 'B3LYP', 'wB97X', 'CAM-B3LYP', 'HSE06', 'HYB_GGA_XC_LC_WPBE'])
@pytest.mark.parametrize('charge', [0, 1])
def test_energy(xc, charge):
    mol = gto.M(atom=XYZ, basis='def2-svp', charge=charge, spin=charge, verbose=0)

    def make():
        if xc == 'HF':
            return mol.HF()
        mf = mol.KS(xc=xc)
        mf.grids.level = 0
        return mf
    ref = pyscf_sgx(make(), 0).run(conv_tol=1e-9)
    mf = cosx(make(), level=0).run(conv_tol=1e-9)
    assert ref.converged and mf.converged
    assert abs(mf.e_tot-ref.e_tot) < 2e-7


def test_exact_exchange_and_reset():
    mol = gto.M(atom=XYZ, basis='def2-svp', verbose=0)
    mf = cosx(mol.HF()).run()
    assert mf.converged
    exact = mol.HF().density_fit(only_dfj=True).run()
    assert abs(mf.e_tot-exact.e_tot) < 1e-4
    moved = mol.set_geom_(mol.atom_coords()+np.random.default_rng(0).normal(size=(6, 3))*.02, unit='B', inplace=False)
    assert abs(mf.reset(moved).kernel()-cosx(moved.HF()).kernel()) < 1e-7
