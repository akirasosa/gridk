"""SCF energies against PySCF's own seminumerical exchange on the same grid."""
import numpy as np
import pytest
from pyscf import gto
from pyscf.scf import addons
from pyscf.sgx import sgx

from gridk import cosx, pyscf_plugin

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


def count_steps(mf):
    """A list that receives the grid level of K at every step of mf."""
    steps, step = [], mf._full_veff

    def counted(*args, **kwargs):
        steps.append(mf.with_df.grids_level_f)
        return step(*args, **kwargs)
    mf._full_veff = counted
    return steps


@pytest.mark.parametrize('xc,charge,shift', [('HF', 1, 0), ('wB97X', 0, .3), ('wB97M-V', 1, 0)])
def test_coarse_steps_do_not_change_the_energy(xc, charge, shift):
    mol = gto.M(atom=XYZ, basis='def2-svp', charge=charge, spin=charge, verbose=0)

    def make():
        mf = mol.HF() if xc == 'HF' else mol.KS(xc=xc)
        if xc != 'HF':
            mf.grids.level = mf.nlcgrids.level = 1
        return mf
    ref, mf = cosx(make(), two_grids=False), cosx(make())
    mf.level_shift = ref.level_shift = shift
    steps = count_steps(mf)
    ref.run(conv_tol=1e-9), mf.run(conv_tol=1e-9)
    assert ref.converged and mf.converged
    assert abs(mf.e_tot-ref.e_tot) < 1e-8 and abs(mf.mo_energy-ref.mo_energy).max() < 1e-4
    assert steps.count(1) <= 4 < steps.count(-1) and steps[-1] == 1
    # PySCF does not count its extra step for ref. A correction applied to the last Fock matrix alone costs more.
    assert mf.cycles <= ref.cycles+3


def test_coarse_steps_with_nearly_dependent_functions():
    """They are the worst case for the overlap on the coarse grid, and for the correction."""
    for atoms in 8, 14:
        chain = '; '.join(f'H 0 {.3*(i%2)} {.45*i}' for i in range(atoms))
        mol = gto.M(atom=chain, basis='def2-tzvpd', verbose=0)
        ref, mf = cosx(mol.HF(), two_grids=False).run(conv_tol=1e-9), cosx(mol.HF())
        steps = count_steps(mf)
        mf.run(conv_tol=1e-6)
        assert mf.converged and abs(mf.e_tot-ref.e_tot) < 1e-6
        assert len(steps) < 20 and steps.count(1) <= 3


def test_coarse_steps_with_filled_d_shells():
    """Their density near the nucleus needs more points for each shell of the coarse grid."""
    mol = gto.M(atom='Zn 0 0 0; S 0 0 2.05', basis='def2-svp', verbose=0)
    ref, mf = (cosx(mol.HF(), two_grids=two).run(conv_tol=1e-6) for two in (False, True))
    assert mf.converged and abs(mf.e_tot-ref.e_tot) < 1e-6 and mf.cycles <= ref.cycles+3


def test_scf_goes_on_if_the_last_fine_step_is_not_converged(monkeypatch):
    monkeypatch.setattr(pyscf_plugin, '_MODEL_ERROR', 0.)
    mol = gto.M(atom=XYZ, basis='def2-svp', verbose=0)
    mf = cosx(mol.HF())
    steps = count_steps(mf)
    mf.run(conv_tol=1e-12, conv_tol_grad=1e-7)
    assert mf.converged and steps.count(1) > 2
    assert np.linalg.norm(mf.get_grad(mf.mo_coeff, mf.mo_occ)) < 1e-6
    assert mf.with_df._engine(0).single < 1e-6  # hardly anything in single precision


def test_an_unfinished_scf_returns_an_energy_of_the_fine_grids():
    mol = gto.M(atom=XYZ, basis='def2-svp', verbose=0)
    mf = cosx(mol.HF())
    seen = []
    mf.callback = lambda envs: seen.append(mf.energy_tot(envs['dm']))  # not a step of the SCF
    mf.run(max_cycle=2)
    assert not mf.converged
    assert abs(mf.e_tot-seen[-1]) < 1e-10
    assert abs(mf.e_tot-mf.energy_tot(mf.make_rdm1())) < 1e-10


def test_settings_that_keep_the_fine_grids():
    mol = gto.M(atom=XYZ, basis='def2-svp', verbose=0)
    smeared, raised = addons.smearing(cosx(mol.HF()), sigma=.01), cosx(mol.HF(), level=0)
    raised.with_df.grids_level_f = 1  # PySCF's own change of the level
    for mf in smeared, raised:
        steps = count_steps(mf)
        mf.run()
        assert mf.converged and set(steps) == {1}
        assert abs(mf.e_tot-mf.energy_tot()) < 1e-8


def test_one_electron():
    mol = gto.M(atom='H 0 0 0', basis='def2-svp', spin=1, verbose=0)
    assert cosx(mol.HF()).kernel() == mol.HF().kernel()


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
