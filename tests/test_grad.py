"""Forces against finite differences of the energies they belong to."""
import numpy as np
import pytest
from pyscf import gto
from pyscf.dft.gen_grid import becke_lko

from gridk import cosx, engine, grad
from gridk.coulomb import Coulomb
from gridk.pyscf_plugin import GridK
from test_engine import ISAS

BASIS = {'H1': [[l, [1.9, .4], [.5, .7]] for l in range(4)] + [[4, [.8, 1.]], [2, [.3, 1.]]],
         'H2': [[0, [3., .4, 0.], [2., .5, .3], [.4, .2, .9]]] + [[l, [.6+.1*l, 1.]] for l in range(1, 5)]}
AUX = {'H1': [[l, [1.1+.2*l, 1.]] for l in range(6)], 'H2': [[l, [.9, .4], [.5, .7]] for l in range(6)]}
X = np.array([[.1, .2, -.3], [.9, -.5, 1.1], [1.2, 1.9, .1]])
V = np.array([[.3, -.5, .8], [-.7, .4, .2], [.6, .9, -.4]])


def slope(f, x, v, h=4e-3):
    """Central differences, extrapolated from two steps."""
    d = [(f(x+s*v)-f(x-s*v))/(2*s) for s in (h, h/2)]
    return (4*d[1]-d[0])/3


def density(n):
    d = np.random.default_rng(1).normal(size=(n, n))*.1
    return d+d.T+np.eye(n)


def grid(x, cart, fit=True):
    mol = gto.M(atom=[(a, r) for a, r in zip(('H1', 'H2', 'H1'), x)], basis=BASIS, unit='B', cart=cart, spin=1, verbose=0)
    df = GridK(mol)
    df.fit_ovlp, df.tol, df.grids_thrd = fit, 1e-15, 0
    return df.build(0)


@pytest.mark.parametrize('isa', ISAS)
@pytest.mark.parametrize('op', [(1., 0., 0.), (0., 1., .3), (.2, .7, .4)], ids=['coulomb', 'long', 'mixed'])
def test_exchange(isa, op):
    engine.isa(isa)
    for cart, fit in ((False, False), (True, True)):
        df = grid(X, cart, fit)
        dm = density(df.mol.nao)
        g = grad.exchange(df._get_engine(op), dm, df.grids)
        ref = slope(lambda x: np.vdot(grid(x, cart, fit)._get_engine(op).get_k(dm), dm), X, V)
        assert abs((g*V).sum()-ref) < 1e-7*abs(g).max()


@pytest.mark.parametrize('isa', ISAS)
def test_coulomb(isa):
    engine.isa(isa)

    def make(x):
        mol = grid(x, False).mol
        return Coulomb(mol, gto.M(atom=mol.atom, basis=AUX, unit='B', spin=1, verbose=0), thr=0)
    dm = density(make(X).mol.nao)
    g = grad.coulomb(make(X), dm)
    assert abs((g*V).sum()-slope(lambda x: np.vdot(make(x).get_j(dm), dm)/2, X, V)) < 1e-7*abs(g).max()


def test_weights_of_atoms_five_bohr_apart():
    """Where the distance between two atoms saturates; PySCF's own derivative is wrong there."""
    x, v = np.array([[0, 0, 0], [0, 0, 4.9], [1., 3., 2.]]), V
    rng = np.random.default_rng(2)
    own, at = rng.integers(3, size=400), rng.normal(size=(400, 3))*3
    e, vol = rng.normal(size=400), rng.uniform(1, 2, 400)

    def weights(x):
        mol = gto.M(atom=[('O', r) for r in x], unit='B', verbose=0)
        g = mol.RKS().grids
        g.becke_scheme = becke_lko
        p = grad.rks_grad._get_lko_partition_functions(mol, 0, g.radii_adjust, g.atomic_radii)[0](at+x[own])
        return g, vol*p[own, np.arange(400)]/p.sum(axis=0)
    g, w = weights(x)
    out = grad.weight_response(g, at+x[own], w, own, e)
    ref = slope(lambda y: weights(y)[1] @ e, x, v, 1e-3)
    assert abs((out*v).sum()-ref) < 1e-7*abs(out).max()
    # points near another atom, where the weight is far below the rounding error of the switching function
    line = np.outer(np.linspace(4.5, 4.9, 400), [0, 0, 1.])
    out = grad.weight_response(g, line, np.full(400, 1e-20), np.zeros(400, int), np.ones(400))
    assert 0 < abs(out).max() < 1e-12


@pytest.mark.parametrize('xc,kind', [('HF', 'R'), ('HF', 'U'), ('HF', 'RO'), ('B3LYP', 'U'), ('B3LYP', 'RO'), ('CAM-B3LYP', 'R'), ('HYB_GGA_XC_LC_BLYP', 'R')])
def test_total_energy(xc, kind):
    spin = int(kind != 'R')
    atoms, v = 'O 0 0 .1; H .76 .1 .6; H -.7 .05 .68', V

    def make(x=None):
        mol = gto.M(atom=atoms, basis='def2-svp', charge=spin, spin=spin, verbose=0)
        if x is not None:
            mol.set_geom_(x, unit='B')
        mf = getattr(mol, kind+('HF' if xc == 'HF' else 'KS'))()
        if xc != 'HF':
            mf.xc, mf.grids.level = xc, 0
        mf = cosx(mf, level=0)
        mf.with_df.grids_thrd = 0
        return mf.run(conv_tol=1e-12, conv_tol_grad=1e-7)
    mf = make()
    g = mf.nuc_grad_method()
    g.grid_response = True
    de = g.as_scanner()(mf.mol)[1]  # what geometry optimizers call
    assert abs((de*v).sum()-slope(lambda x: make(x).e_tot, mf.mol.atom_coords(), v, 2e-3)) < 1e-6


def test_no_silent_approximation():
    mol = gto.M(atom='O 0 0 .1; H .76 .1 .6; H -.7 .05 .68', basis='def2-svp', verbose=0)
    for symmetry in (False, True):
        with pytest.raises(NotImplementedError):  # its energy has no J and K
            cosx(gto.M(atom='H 0 0 0; H 0 0 1', charge=1, spin=1, symmetry=symmetry, verbose=0).UHF()).nuc_grad_method()
    with pytest.raises(NotImplementedError):  # PySCF has J here, on another path
        cosx(gto.M(atom='O 0 0 0', basis='def2-svp', cart=True, verbose=0).HF(), level=0).run().nuc_grad_method().kernel()
    with pytest.raises(ValueError):
        grad.exchange(engine.Engine(mol, np.zeros((1, 3)), np.ones(1), fit_overlap=False), np.eye(mol.nao), None)


def test_given_orbitals_are_used():
    mol = gto.M(atom='O 0 0 .1; H .76 .1 .6; H -.7 .05 .68', basis='def2-svp', verbose=0)
    mf = cosx(mol.HF(), level=0).run()
    g, ref = mf.nuc_grad_method(), mf.nuc_grad_method().kernel()
    args = mf.mo_energy, mf.mo_coeff, mf.mo_occ
    mf.mo_coeff = np.linalg.qr(mf.mo_coeff)[0]
    assert abs(g.kernel(*args)-ref).max() < 1e-9
