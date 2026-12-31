"""Density-fitted Coulomb matrices against libcint, for every instruction set available here."""
import numpy as np
import pytest
from pyscf import df, gto

from gridk import engine
from gridk.coulomb import Coulomb
from test_engine import ISAS, molecule


@pytest.mark.parametrize('isa', ISAS)
def test_against_libcint(isa):
    mol = molecule()
    # s to h, contracted and not; one centre is far away, for the asymptotic Boys function
    aux = gto.M(atom='H1 .1 .2 -.3; H2 .9 -.5 1.1; H3 9 8 -7', unit='B', verbose=0, spin=None, basis={
        'H1': [[0, [9., .3], [2., .8]]] + [[k, [.7+.2*k, 1.]] for k in range(6)],
        'H2': [[2, [1.3, .4], [.5, .6]], [5, [2., 1.]]], 'H3': [[k, [.9, 1.]] for k in range(5)]})
    dm = np.random.default_rng(4).normal(size=(mol.nao, mol.nao))
    dm += dm.T
    j3c = df.incore.aux_e2(mol, aux, 'int3c2e')
    ref = np.einsum('mnp,p->mn', j3c, np.linalg.solve(aux.intor('int2c2e'), np.einsum('mnp,mn->p', j3c, dm)))
    before = engine.isa()
    try:
        engine.isa(isa)
        j = Coulomb(mol, aux, thr=0).get_j(dm)
    finally:
        engine.isa(before)
    assert abs(j-ref).max() < 1e-11*abs(ref).max()
