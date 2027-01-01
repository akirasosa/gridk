"""Exchange-correlation energies and matrices against PySCF."""
import numpy as np
import pytest
from pyscf import gto, lib
from pyscf.dft import numint

from gridk import cosx, xc

XYZ = 'C 0 .4 0; O 1.2 .2 0; N -.95 -.55 0; H -.4 1.44 0; H -.7 -1.5 0; H -1.95 -.4 0'


@pytest.mark.parametrize('spin', [0, 1])
@pytest.mark.parametrize('functional', ['LDA,VWN', 'PBE', 'wB97M-V'])
def test_matrix(functional, spin):
    mol = gto.M(atom=XYZ, basis='def2-svpd', charge=spin, spin=spin, cart=bool(spin), verbose=0)
    mf = mol.KS(xc=functional)
    mf.grids.level = 0
    mf.grids.build(with_non0tab=True)
    dm = mol.RKS().get_init_guess(key='vsap')
    if spin:  # different orbitals for the two spins
        c, occ = np.array([dm.mo_coeff, dm.mo_coeff]), np.array([dm.mo_occ > 0]*2, float)
        occ[1, np.flatnonzero(occ[1])[-3]] = 0
        dm = lib.tag_array(mf.make_rdm1(c, occ), mo_coeff=c, mo_occ=occ)
    name = 'nr_uks' if spin else 'nr_rks'
    ref = getattr(numint.NumInt(), name)(mol, mf.grids, functional, dm)
    for d in (dm, np.array(dm)):  # with and without orbitals
        out = getattr(xc.NumInt(), name)(mol, mf.grids, functional, d)
        for a, b in zip(out, ref):
            assert np.shape(a) == np.shape(b)
            assert abs(np.subtract(a, b)).max() < 1e-9


def test_only_plain_integrators_are_replaced():
    class Special(numint.NumInt):
        pass
    mol = gto.M(atom='H 0 0 0; F 0 0 .9', basis='def2-svp', verbose=0)
    mf = mol.KS(xc='B3LYP')
    wrapped = cosx(mf)
    assert type(wrapped._numint) is xc.NumInt
    assert type(mf._numint) is type(wrapped.undo_sgx()._numint) is numint.NumInt
    mf._numint = Special()
    assert type(cosx(mf)._numint) is Special
