"""SCF energies against PySCF's own seminumerical exchange on the same grid."""
import numpy as np
import pytest
from pyscf import gto
from pyscf.sgx import sgx

from gridk import cosx

XYZ = 'C 0 .4 0; O 1.2 .2 0; N -.95 -.55 0; H -.4 1.44 0; H -.7 -1.5 0; H -1.95 -.4 0'


def pyscf_sgx(mf, level):
    mf = sgx.sgx_fit(mf, pjs=True)
    mf.with_df.grids_level_i = mf.with_df.grids_level_f = level
    mf.with_df.sgx_tol_energy = mf.with_df.sgx_tol_potential = 1e-13
    return mf


@pytest.mark.parametrize('xc', ['HF', 'B3LYP', 'wB97X', 'CAM-B3LYP', 'HSE06', 'HYB_GGA_XC_LC_WPBE', 'wB97M-V'])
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
    assert abs(mf.e_tot-ref.e_tot) < 1e-8


@pytest.mark.parametrize('xc', ['HF', 'wB97X'])
def test_gradient(xc):
    """The gradient, which PySCF computes, belongs to the energy from gridk."""
    mol = gto.M(atom=XYZ, basis='def2-svp', verbose=0)

    def energy(mol):
        mf = mol.HF() if xc == 'HF' else mol.KS(xc=xc)
        mf = cosx(mf).run(conv_tol=1e-11)
        assert mf.converged
        return mf
    g = energy(mol).nuc_grad_method()
    g.grid_response = True
    e = []
    for step in (1e-3, -1e-3):
        x = mol.atom_coords()
        x[1, 0] += step
        e.append(energy(mol.set_geom_(x, unit='B', inplace=False)).e_tot)
    assert abs(g.kernel()[1, 0]-(e[0]-e[1])/2e-3) < 1e-6


def test_exact_exchange_and_reset():
    mol = gto.M(atom=XYZ, basis='def2-svp', verbose=0)
    mf = cosx(mol.HF()).run()
    assert mf.converged
    exact = mol.HF().density_fit(only_dfj=True).run()
    assert abs(mf.e_tot-exact.e_tot) < 1e-4
    moved = mol.set_geom_(mol.atom_coords()+np.random.default_rng(0).normal(size=(6, 3))*.02, unit='B', inplace=False)
    assert abs(mf.reset(moved).kernel()-cosx(moved.HF()).kernel()) < 1e-7


def test_response_densities_use_the_same_coulomb_matrix():
    mol = gto.M(atom=XYZ, basis='def2-svp', verbose=0)
    dm = np.random.default_rng(1).normal(size=(2, mol.nao, mol.nao))
    a, b = pyscf_sgx(mol.HF(), 0), cosx(mol.HF(), level=0)
    a.build(), b.build()
    for hermi in (0, 1):
        d = dm+dm.transpose(0, 2, 1) if hermi else dm
        (ja, ka), (jb, kb) = (m.get_jk(mol, d, hermi=hermi) for m in (a, b))
        assert abs(ja-jb).max() < 1e-8
        assert abs(ka-kb).max() < 1e-6


def test_cartesian_basis():
    mol = gto.M(atom=XYZ, basis='def2-svp', cart=True, verbose=0)
    assert abs(cosx(mol.HF(), level=0).kernel()-pyscf_sgx(mol.HF(), 0).kernel()) < 1e-8
