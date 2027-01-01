"""Each integral class and operator against libcint, for every instruction set available here."""
import numpy as np
import pytest
from pyscf import gto, lib

from gridk import engine
from gridk.engine import BLK, Engine

ISAS = []
for _i in ('avx512', 'avx2', 'generic'):
    try:
        engine.isa(_i), ISAS.append(_i)
    except ValueError:
        pass


def molecule(cart=False):
    # s to g on two centres, contracted and not; the second s shell is a general contraction
    b = {'H1': [[l, [1.9, .4], [.5, .7]] for l in range(4)] + [[4, [.8, 1.]], [2, [.3, 1.]]],
         'H2': [[0, [30., .1, 0.], [2., .5, .3], [.4, .2, .9]]] + [[l, [.6+.1*l, 1.]] for l in range(1, 5)]}
    return gto.M(atom='H1 .1 .2 -.3; H2 .9 -.5 1.1', basis=b, cart=cart, verbose=0)


def reference(mol, xyz, w, dm, a, b, omega):
    x = mol.eval_gto('GTOval', xyz)
    v = a*mol.intor('int1e_grids', grids=xyz) if a else 0
    if b:
        with mol.with_range_coulomb(omega):
            v = v + b*mol.intor('int1e_grids', grids=xyz)
    k = np.einsum('gm,g,gnl,gl->mn', x, w, v, x @ dm, optimize=True)
    return (k+k.T)/2


@pytest.mark.parametrize('isa', ISAS)
@pytest.mark.parametrize('op', [(1., 0., 0.), (0., 1., .3), (.2, .7, .4), (1., -1., .3)], ids=['coulomb', 'long', 'mixed', 'short'])
def test_against_libcint(isa, op):
    engine.isa(isa)
    rng = np.random.default_rng(1)
    for cart in (False, True):
        mol = molecule(cart)
        # near and far points, so that both branches of the Boys function are used
        xyz = np.vstack([rng.normal(size=(BLK+30, 3)), rng.normal(size=(BLK, 3))*8])
        w = rng.uniform(.1, 1, len(xyz))
        dm = rng.normal(size=(mol.nao, mol.nao))
        dm += dm.T
        ref = reference(mol, xyz, w, dm, *op)
        e = Engine(mol, xyz, w, *op, thr=0, fit_overlap=False)
        assert abs(e.get_k(dm)-ref).max() < 1e-12*abs(ref).max()
        e.thr, e.single = 1e-30, 1e60  # everything in single precision
        assert 1e-9 < abs(e.get_k(dm)-ref).max()/abs(ref).max() < 1e-6


def test_single_precision_by_default():
    """Small contributions only: the error stays near the threshold of 1e-9, also far from the origin."""
    engine.isa(ISAS[0])
    mol = gto.M(atom='O 500 0 .1; H 500.76 .1 .6; H 499.3 .05 .68', basis='def2-tzvpd', verbose=0)
    grids = mol.RKS().grids
    grids.level = 0
    grids.build()
    e, dm = Engine(mol, grids.coords, grids.weights), mol.RHF().get_init_guess()
    k, e.single = e.get_k(dm), 0
    assert 0 < abs(k-e.get_k(dm)).max() < 5e-9


def test_low_rank_density_gives_the_same_k():
    engine.isa(ISAS[0])
    rng = np.random.default_rng(2)
    mol = molecule()
    xyz, w = rng.normal(size=(300, 3)), rng.uniform(size=300)
    c, occ = rng.normal(size=(mol.nao, 5)), np.array([2., 0, 2, 1, .5])
    dm = (c*occ) @ c.T
    e = Engine(mol, xyz, w, thr=0, fit_overlap=False)
    k = e.get_k(dm)
    assert abs(e.get_k(lib.tag_array(dm, mo_coeff=c, mo_occ=occ))-k).max() < 1e-12*abs(k).max()


def test_threads_do_not_change_k():
    before = engine._threads
    try:
        rng = np.random.default_rng(3)
        mol = molecule()
        xyz, w = rng.normal(size=(1500, 3)), rng.uniform(size=1500)
        dm = np.eye(mol.nao)
        k = []
        for n in (1, 3):
            assert engine.num_threads(n) == n
            k.append(Engine(mol, xyz, w).get_k(dm))
        assert abs(k[0]-k[1]).max() < 1e-12*abs(k[0]).max()
    finally:
        engine.num_threads(before)
