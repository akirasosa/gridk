"""gridk.cuda without a GPU: the same code on the CPU against the rest of gridk, whose values are tested elsewhere."""
import os
import shutil
import sys

import numpy as np
import pytest
from pyscf import dft, gto
from pyscf.dft.gen_grid import becke_lko, original_becke

import gridk

torch = pytest.importorskip('torch')
if sys.platform != 'linux' or not shutil.which('c++'):
    pytest.skip('needs a compiler with OpenMP', allow_module_level=True)
from gridk.cuda import basis, cosx, scf  # noqa: E402
from gridk.cuda.prepare import partition_on  # noqa: E402

XYZ = 'O 0 0 0; C 0 .2 1.2; H .9 .3 1.8; H -.9 .3 1.8'


@pytest.fixture(autouse=True, scope='module')
def _library(tmp_path_factory):
    with pytest.MonkeyPatch.context() as m:
        if 'GRIDK_CACHE' not in os.environ:
            m.setenv('GRIDK_CACHE', str(tmp_path_factory.mktemp('cache')))
        yield


def pair(xc, spin=0, basis='def2-svp', atom=XYZ, conv=1e-11):
    """The same calculation on the CPU and with the code for the GPU."""
    mol = gto.M(atom=atom, basis=basis, ecp=basis if 'I' in atom else {}, charge=spin, spin=spin, verbose=0)
    for make, options in ((gridk.cosx, {}), (cosx, {'device': 'cpu'})):
        mf = mol.HF() if xc == 'hf' else mol.KS(xc=xc)
        if xc != 'hf':
            mf.grids.level = 0
        mf.conv_tol = conv
        yield make(mf, level=0, **options)


# With and without range separation, and both numbers of spins. TZVPD brings f functions, and iodine h functions for fitting
# and a pseudopotential.
@pytest.mark.parametrize('xc,spin,basis,atom', [
    ('wb97x', 0, 'def2-tzvpd', 'O 0 0 0; H 0 .76 .59; H 0 -.76 .59'), ('m062x', 1, 'def2-svp', XYZ), ('hf', 0, 'def2-svp', 'H 0 0 0; I .1 .2 1.6')])
def test_energy_and_forces(xc, spin, basis, atom):
    ref, mf = pair(xc, spin, basis, atom)
    assert abs(mf.kernel()-ref.kernel()) < 1e-7 and mf.converged
    assert abs(np.array(mf.mo_energy)-ref.mo_energy).max() < 2e-6
    assert np.array_equal(mf.mo_occ, ref.mo_occ)
    for response in (False, True):
        g, g_ref = (m.nuc_grad_method().set(grid_response=response).kernel() for m in (mf, ref))
        assert abs(g-g_ref).max() < 2e-6


def test_little_memory(monkeypatch):
    """Nothing is kept, K takes its blocks in parts, and the orbitals come from single precision."""
    _, mf = pair('wb97x')
    e, g = mf.kernel(), mf.nuc_grad_method().kernel()
    for m in (basis, scf):
        monkeypatch.setattr(m, 'free_memory', lambda dev: 0)
    monkeypatch.setattr(scf, 'K_BYTES', 1e6)
    monkeypatch.setattr(scf.Orbitals, 'small', 0)
    _, mf = pair('wb97x')
    assert abs(mf.kernel()-e) < 1e-7
    assert mf._gpu.store == 'cpu' and mf._gpu.exchange.chunk < mf._gpu.exchange.eng.nblk
    assert abs(mf.nuc_grad_method().kernel()-g).max() < 2e-6


def test_orbitals_from_single_precision(monkeypatch):
    """They are as good as those from double precision."""
    monkeypatch.setattr(scf.Orbitals, 'small', 0)
    a, b = torch.as_tensor(np.random.default_rng(0).normal(size=(2, 40, 40)))
    q, d = torch.linalg.qr(a)[0], torch.logspace(-5.9, 1, 40, dtype=torch.float64)  # some functions are nearly dependent
    o, f = scf.Orbitals(q*d @ q.T), q*d.sqrt() @ (b+b.T) @ (q*d.sqrt()).T
    c, ref = o.lowest(f, 7), o.all(f)[1][:, :7]
    assert abs((c.T @ o.s @ ref).norm()**2-7) < 1e-9


def test_rounding_errors_do_not_stop_the_scf():
    """If they differed from one iteration to the next, the orbital gradient would stay near 1e-6."""
    chain = '; '.join(f'H 0 {.3*(i%2)} {.45*i}' for i in range(14))  # with nearly dependent functions, which make errors large
    for xc, atom, limit in ('wb97x', 'O 0 0 0; H 0 .76 .59; H 0 -.76 .59', 2e-8), ('pbe', chain, 5e-6), ('hf', chain, 3e-7):
        _, mf = pair(xc, basis='def2-tzvpd', atom=atom, conv=1e-6)
        mf.conv_tol_grad = limit
        mf.kernel()
        assert mf.converged


def test_nearly_dependent_functions():
    """They make rounding errors large, which in big molecules can pull an empty orbital below the occupied ones."""
    ref, mf = pair('hf', basis='def2-tzvpd', atom='; '.join(f'H 0 {.3*(i%2)} {.45*i}' for i in range(8)), conv=1e-6)
    ref.kernel(), mf.kernel()
    assert abs(mf.mo_energy-ref.mo_energy).max() < .01


@pytest.mark.parametrize('scheme', [original_becke, becke_lko])
def test_weights_of_the_grid(scheme):
    # the last atom is far away, so that its share is dropped in single precision
    grids = dft.gen_grid.Grids(gto.M(atom=XYZ+'; He 0 0 30', verbose=0))
    grids.level, grids.becke_scheme = 0, scheme
    ref = grids.build().weights
    with partition_on('cpu'):
        assert abs(grids.build().weights-ref).max() < 1e-11*abs(ref).max()


def test_dispersion():
    """Energy and forces include it, as with PySCF."""
    pytest.importorskip('pyscf.dispersion')
    ref, mf = pair('b3lyp-d3bj')
    assert abs(mf.kernel()-ref.kernel()) < 1e-7
    assert abs(mf.nuc_grad_method().kernel()-ref.nuc_grad_method().kernel()).max() < 2e-6


def test_forces_keep_the_grid_of_the_energy():
    _, mf = pair('pbe')
    mf.kernel()
    g = mf.nuc_grad_method().set(grid_response=True)
    before = g.kernel()
    mf.grids.set(level=1).build()
    assert abs(g.kernel()-before).max() < 1e-9
    other = g.set(grids=mf.grids).kernel()
    assert 1e-5 < abs(other-before).max() < .1  # a grid for the gradient alone, as in PySCF


def test_methods_for_the_cpu_afterwards():
    """They are those of gridk.cosx, also with a functional that is not that of the name."""
    ref, mf = pair('wb97x')
    for m in (ref, mf):
        m.define_xc_(lambda xc, *args, **kwargs: m._numint.libxc.eval_xc('pbe', *args, **kwargs), 'GGA', hyb=.25)
    assert abs(mf.kernel()-ref.kernel()) < 1e-7 and abs(mf.energy_tot()-mf.e_tot) < 1e-7
    a, b = (m.nuc_grad_method().kernel(m.mo_energy, m.mo_coeff.copy(), m.mo_occ) for m in (ref, mf))  # not the orbitals kept on the GPU
    assert abs(a-b).max() < 2e-6


def test_coarse_steps_do_not_change_the_energy(monkeypatch):
    _, mf = pair('hf', conv=1e-9)
    fine, fock = [], scf.Device.fock
    monkeypatch.setattr(scf.Device, 'fock', lambda *args: fine.append(args[-1]) or fock(*args))
    energy = mf.kernel()
    assert mf.converged and fine[-1] and 2*sum(fine) < len(fine)
    steps, mf.two_grids = len(fine), False
    assert abs(energy-mf.kernel()) < 1e-8
    assert steps <= len(fine)-steps+2


def test_last_step_decides(monkeypatch):
    """An SCF whose orbitals change in the step after the last test has not converged, and goes on if it may."""
    _, mf = pair('hf', basis='sto-3g', conv=1e-6)
    lowest, steps = scf.Orbitals.lowest, []
    monkeypatch.setattr(scf.Orbitals, 'lowest', lambda o, f, k: steps.append(1) or lowest(o, f, k))
    energy, last = mf.kernel(), len(steps)
    monkeypatch.setattr(scf.Orbitals, 'lowest', lambda o, f, k: steps.append(1) or (
        o.all(f)[1][:, 1:k+1].contiguous() if len(steps) == last else lowest(o, f, k)))
    for cycles, converged in (last, False), (50, True):
        steps.clear()
        mf.max_cycle = cycles
        assert (abs(mf.kernel()-energy) < 1e-6) == mf.converged == converged


def test_scanner_follows_the_geometry():
    """Also a functional without exact exchange."""
    _, mf = pair('pbe')
    scan = mf.nuc_grad_method().as_scanner()
    scan(mf.mol)
    moved = mf.mol.set_geom_(mf.mol.atom_coords()*1.02, unit='B', inplace=False)
    e, g = scan(moved)
    fresh = next(pair('pbe', atom='; '.join(f'{moved.atom_symbol(i)} {x} {y} {z}' for i, (x, y, z) in enumerate(moved.atom_coords(unit='Angstrom')))))
    assert abs(e-fresh.kernel()) < 1e-7 and abs(g-fresh.nuc_grad_method().kernel()).max() < 2e-6


def test_refuses_what_it_cannot_do():
    mol = gto.M(atom='He', basis='def2-svp', verbose=0)
    with pytest.raises(NotImplementedError):
        cosx(mol.ROHF())
    mf = mol.HF()
    mf.get_hcore = lambda *args: np.eye(mol.nao)
    with pytest.raises(NotImplementedError):
        cosx(mf)
    with pytest.raises(NotImplementedError):
        cosx(mol.KS(xc='wb97m-v'), device='cpu').kernel()
    later = cosx(mol.HF(), device='cpu')
    later.get_hcore = mf.get_hcore
    for changed in (later, cosx(mol.HF(), device='cpu').PCM()):
        with pytest.raises(NotImplementedError):
            changed.kernel()
    for nuclei in ({'basis': 'gth-dzvp', 'pseudo': 'gth-pade'}, {'basis': 'def2-svp', 'nucmod': 'G'}):
        with pytest.raises(NotImplementedError):
            cosx(gto.M(atom='He', verbose=0, **nuclei).HF(), device='cpu').kernel()
