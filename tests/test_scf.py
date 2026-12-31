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


# one functional for each way the exchange operator is built, and both restricted and unrestricted
@pytest.mark.parametrize('xc,charge', [('HF', 1), ('HSE06', 0), ('HYB_GGA_XC_LC_WPBE', 0), ('wB97M-V', 1)])
def test_energy(xc, charge):
    mol = gto.M(atom=XYZ, basis='def2-svp', charge=charge, spin=charge, verbose=0)

    def make():
        if xc == 'HF':
            return mol.HF()
        mf = mol.KS(xc=xc)
        mf.grids.level = mf.nlcgrids.level = 0
        return mf
    ref = pyscf_sgx(make(), 0).run(conv_tol=1e-9)
    mf = cosx(make(), level=0).run(conv_tol=1e-9)
    assert ref.converged and mf.converged
    assert abs(mf.e_tot-ref.e_tot) < 1e-8


@pytest.mark.parametrize('kind,charge', [('RKS', 0), ('ROKS', 1)])
def test_gradient(kind, charge):
    """The gradient, which PySCF computes, belongs to the energy from gridk."""
    mol = gto.M(atom=XYZ, basis='def2-svp', charge=charge, spin=charge, verbose=0)

    def energy(mol):
        mf = cosx(getattr(mol, kind)(xc='wB97X')).run(conv_tol=1e-11)
        assert mf.converged
        return mf
    g = energy(mol).nuc_grad_method()
    g.grid_response = True
    scan = g.as_scanner()  # what geometry optimisers use
    e = []
    for step in (1e-3, -1e-3):
        x = mol.atom_coords()
        x[1, 0] += step
        e.append(energy(mol.set_geom_(x, unit='B', inplace=False)).e_tot)
    assert abs(scan(mol)[1][1, 0]-(e[0]-e[1])/2e-3) < 1e-6


def test_exact_exchange_and_reset():
    mol = gto.M(atom=XYZ, basis='def2-svp', verbose=0)
    mf = cosx(mol.HF()).run()
    assert mf.converged
    exact = mol.HF().density_fit(only_dfj=True).run()
    assert abs(mf.e_tot-exact.e_tot) < 1e-4
    moved = mol.set_geom_(mol.atom_coords()+np.random.default_rng(0).normal(size=(6, 3))*.02, unit='B', inplace=False)
    dm, fresh = mf.make_rdm1(), cosx(moved.HF())
    fresh.build()
    assert abs(np.subtract(mf.reset(moved).get_jk(moved, dm), fresh.get_jk(moved, dm))).max() < 1e-10
    assert abs(mf.kernel()-fresh.kernel()) < 1e-7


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


def test_wrapping_twice_and_unwrapping():
    mol = gto.M(atom='H 0 0 0; F 0 0 .9', basis='def2-svp', verbose=0)
    mf = cosx(mol.KS(xc='wB97X'), level=0)
    e = mf.kernel()
    plain = mf.undo_sgx()
    assert type(plain) is type(mol.KS())
    for again in (cosx(mf, level=0), cosx(plain, level=0)):
        e2, g = again.nuc_grad_method().as_scanner()(mol)
        assert abs(e2-e) < 1e-8


def test_unsupported_objects_are_refused():
    mol = gto.M(atom='H 0 0 0; F 0 0 .9', basis='def2-svp', verbose=0)
    for mf in (mol.HF().newton(), mol.GHF()):
        with pytest.raises(NotImplementedError):
            cosx(mf)
    cosx(mol.HF()).PCM().nuc_grad_method()
    with pytest.raises(NotImplementedError):  # PySCF would leave out the solvent
        cosx(mol.HF().PCM().density_fit()).nuc_grad_method()
