"""Use gridk for the Coulomb and exchange matrices of a PySCF SCF object."""
from contextlib import contextmanager

import numpy as np
from pyscf import dft, lib, scf
from pyscf.scf import dhf, ghf
from pyscf.df.addons import make_auxmol
from pyscf.lib import logger
from pyscf.sgx import sgx
from pyscf.soscf.newton_ah import _CIAH_SOSCF

from . import grids, xc
from .coulomb import LAUX, Coulomb
from .engine import SINGLE, Engine


# The largest contribution to K in single precision, as a multiple of the convergence limit. Rounding errors change the
# energy from step to step of an SCF, which could not converge if they were above the limit. In a chain of 42 atoms
# they were 5e-8 Hartree for contributions up to 1e-2, 3e-9 for 1e-3 and 1e-10 for 1e-4.
_ROUNDING = 1e5


class GridK(sgx.SGX):
    """PySCF's SGX object with J and K from gridk. J is integral-direct density fitting, as in PySCF."""

    _keys = {'tol', 'conv_tol'}

    def __init__(self, mol, auxbasis=None):
        super().__init__(mol, auxbasis)
        self.tol = 1e-9        # largest contribution to K that may be dropped, per shell pair and block
        self.conv_tol = 1e-9   # that of the SCF, which the rounding errors have to stay below
        self._engines, self._mix, self._coulomb = {}, None, None

    def build(self, level=None):
        self._engines, self._coulomb = {}, None
        level = self.grids_level_f if level is None else level
        if not self.use_opt_grids or not grids.own(level):
            return super().build(level)
        self.grids = grids.exchange_grids(self.mol, level, self.grids_thrd)
        # the rest of PySCF's build(), for response densities
        self._opt = sgx._make_opt(self.mol)
        self._overlap_correction_matrix = self._sgx_block_cond = self._pjs_data = None
        for df in (self._rsh_df or {}).values():
            df.build(level)
        return self

    def reset(self, mol=None):
        self._engines, self._coulomb = {}, None
        return super().reset(mol)

    @contextmanager
    def combined(self, omega, short, long):
        """Until the block ends, get_jk() returns the K of 1/r + (long/short-1) erf(omega r)/r, and
        get_jk(omega=omega) returns zero. The sum short*K + (long-short)*K_omega that PySCF forms is
        then unchanged, but takes one pass over the grid instead of two."""
        self._mix = omega, (long-short)/short
        try:
            yield
        finally:
            self._mix = None

    def _can_fit(self):
        """Set up the Coulomb part; False if the fitting basis is not supported."""
        if self._coulomb is None:
            aux = self.auxmol = make_auxmol(self.mol, self.auxbasis)
            if aux.cart or max(aux.bas_angular(i) for i in range(aux.nbas)) > LAUX:
                return False
            self._coulomb = Coulomb(self.mol, aux)
        return True

    def _engine(self, omega):
        if self._mix and omega == 0:
            op = 1., self._mix[1], self._mix[0]
        elif omega == 0:
            op = 1., 0., 0.
        elif omega > 0:
            op = 0., 1., omega
        else:
            op = 1., -1., -omega
        return self._get_engine(op)

    def _get_engine(self, op):
        if op not in self._engines:
            if self.grids is None:
                self.build()
            proj = next((e.proj for e in self._engines.values()), None)
            self._engines[op] = Engine(self.mol, self.grids.coords, self.grids.weights, *op, fit_overlap=self.fit_ovlp, proj=proj,
                                       atoms=self.grids.atm_idx)
        e = self._engines[op]
        e.thr, e.single = self.tol, min(SINGLE*self.tol, _ROUNDING*self.conv_tol)
        return e

    def jk_force(self, mf, dm):
        """Derivatives of the Coulomb and exchange energies in mf for each atom, at fixed density matrices."""
        from . import grad
        if self.mol.omega or np.iscomplexobj(dm) or not self._can_fit():
            raise NotImplementedError('forces with this fitting basis, a range-separated Coulomb term or complex orbitals')
        coef, occ, dm = getattr(dm, 'mo_coeff', None), getattr(dm, 'mo_occ', None), np.asarray(dm)
        if coef is not None and np.ndim(coef) != dm.ndim:
            coef = None
        if dm.ndim == 2:
            spins, f = [(dm, coef, occ)], .25
        else:
            spins, f = [(dm[i], None if coef is None else coef[i], None if coef is None else occ[i]) for i in (0, 1)], .5
        self.conv_tol = mf.conv_tol
        out = grad.coulomb(self._coulomb, sum(s[0] for s in spins))
        scale, op = exact_exchange(mf)
        for d, c, o in spins if scale else ():
            out -= f*scale*grad.exchange(self._get_engine(op), lib.tag_array(d, mo_coeff=c, mo_occ=o), self.grids)
        return out

    def get_jk(self, dm, hermi=1, vhfopt=None, with_j=True, with_k=True, direct_scf_tol=1e-13, omega=None):
        if with_k and (hermi != 1 or np.iscomplexobj(dm)):  # response densities
            with lib.temporary_env(self, _mix=None):
                vk = super().get_jk(dm, hermi, vhfopt, False, True, direct_scf_tol, omega)[1]
            return (self.get_jk(dm, hermi, vhfopt, True, False, direct_scf_tol, omega)[0] if with_j else None), vk
        vj = vk = None
        if with_j:
            t0 = logger.process_clock(), logger.perf_counter()
            if (self.mol.omega if omega is None else omega) or hermi == 2 or np.iscomplexobj(dm) or not self._can_fit():
                vj = super().get_jk(dm, hermi, vhfopt, True, False, direct_scf_tol, omega)[0]
            else:
                d = np.asarray(dm)
                vj = np.array([self._coulomb.get_j(x) for x in d.reshape(-1, *d.shape[-2:])]).reshape(d.shape)
            logger.timer(self, 'gridk J', *t0)
        if with_k:
            t0 = logger.process_clock(), logger.perf_counter()
            w = self.mol.omega if omega is None else omega
            if self._mix and w == self._mix[0]:
                vk = np.zeros(np.shape(dm))
            elif np.ndim(dm) == 2:
                vk = self._engine(w).get_k(dm)
            else:
                c, occ = getattr(dm, 'mo_coeff', None), getattr(dm, 'mo_occ', None)
                tagged = c is not None and len(c) == len(dm) and np.ndim(occ) == 2
                vk = np.array([self._engine(w).get_k(lib.tag_array(d, mo_coeff=c[i], mo_occ=occ[i]) if tagged else d)
                               for i, d in enumerate(dm)])
            logger.timer(self, 'gridk K', *t0)
        return vj, vk


def exact_exchange(mf):
    """What K is multiplied with, and (a, b, omega) of its operator a/r + b erf(omega r)/r."""
    omega, long, short = mf._numint.rsh_and_hybrid_coeff(mf.xc, spin=mf.mol.spin) if isinstance(mf, scf.hf.KohnShamDFT) else (0, 1, 1)
    if omega == 0:
        return short, (1., 0., 0.)
    if short == 0:
        return long, (0., 1., omega)
    return short, (1., (long-short)/short, omega)


def _gridk(like, auxbasis, level, tol):
    """A GridK object at one grid level, with the output and memory settings of like."""
    df = GridK(like.mol, auxbasis)
    df.verbose, df.stdout, df.max_memory, df.tol = like.verbose, like.stdout, like.max_memory, tol
    df.grids_level_i = df.grids_level_f = level
    df.optk = df.dfj = True
    return df


# modules whose SCF classes have no terms of their own in the gradient
_PLAIN = {'pyscf.'+m for m in ('scf.hf', 'scf.uhf', 'scf.rohf', 'dft.rks', 'dft.uks', 'dft.roks',
                               'dft.rks_symm', 'dft.uks_symm', 'df.df_jk')}


# Orbital gradient, per square root of the number of atoms, at which the first fine step is taken. An earlier one corrects
# the coarse grids less well, and a later one takes more steps.
_SWITCH = .02
# The part of the orbital gradient at a fine step that the coarse grids get wrong afterwards. It was .01 for methanol, up to
# .06 for ZnS and .11 for a chain of hydrogen atoms. Where it is larger than this, the last step can fail and a few more
# follow; a larger value would spare them one or two, but cost a fine step in ordinary molecules.
_MODEL_ERROR = .01


class _DIIS(scf.diis.CDIIS):
    """PySCF's DIIS. When the correction of the coarse grids changes, it is applied to the Fock matrices of earlier steps
    too. Otherwise these have the errors of other grids, and the SCF makes no progress for two or three steps."""

    def __init__(self, mf=None, *args, **kwargs):
        super().__init__(mf, *args, **kwargs)
        self._two = getattr(mf, '_two', None) if not isinstance(mf, scf.rohf.ROHF) else None  # ROHF mixes two Fock matrices
        self._steps, self._shift = [], 0.

    def update(self, s, d, f, *args, **kwargs):
        if self._two is None:
            return super().update(s, d, f, *args, **kwargs)
        shift = 0. if self._two.correction is None else self._two.correction[0]
        if shift is not self._shift:
            change, self._shift = shift-self._shift, shift
            self._buffer, self._diisfile, self._bookkeep, self._head, self._H = {}, None, [], 0, None
            for step in self._steps:
                step[1] = step[1]+change
                super().update(s, *step)
        self._steps = (self._steps+[[np.asarray(d), np.asarray(f)]])[-self.space:]
        return super().update(s, d, f, *args, **kwargs)


class Steps:
    """Which steps of an SCF take the fine grids: one to correct the coarse ones, and the last."""

    def __init__(self, natm):
        self.switch = _SWITCH*natm**.5
        self.fine_next = self.fine = False  # the next step, and the one that runs
        self.gradient0 = None               # orbital gradient where the coarse grids were corrected

    def begin(self):
        """Start a step. True if it is on the fine grids."""
        self.fine, self.fine_next = self.fine_next, False
        return self.fine

    def plan(self, gradient, limit, converged):
        """Choose the grids of the next step. limit: that of the SCF for the gradient; converged: what its test says."""
        if self.fine:
            self.gradient0 = gradient
        if self.gradient0 is None:
            self.fine_next = converged or gradient < self.switch
        else:
            error = _MODEL_ERROR*self.gradient0
            self.fine_next = converged or not self.fine and limit < error and gradient < 2*error


class _TwoGrids:
    """Coarse grids during an SCF, corrected at a few densities D0 with the grids that the user asked for:

        F(D) = F_coarse(D) + F_fine(D0) - F_coarse(D0)

    Energy and Fock matrix stay consistent, and the error is of second order in D - D0."""

    def __init__(self, mf):
        df = mf.with_df
        self.grids = {'with_df': df}
        if exact_exchange(mf)[0]:
            coarse = self.grids['with_df'] = _gridk(df, df._auxbasis, -1, df.tol)
            coarse.fit_ovlp = df.fit_ovlp and 'root'
        for name in ('grids', 'nlcgrids') if isinstance(mf, scf.hf.KohnShamDFT) else ():
            g = self.grids[name] = getattr(mf, name)
            if g.level > 0 or g.atom_grid:
                g = self.grids[name] = dft.gen_grid.Grids(mf.mol)
                g.verbose, g.stdout, g.level = mf.verbose, mf.stdout, 0
        self.useful = any(g is not getattr(mf, name) for name, g in self.grids.items())
        self.steps = Steps(mf.mol.natm)
        self.correction = None         # Fock matrix, density matrix D0, energy at D0

    def veff(self, mf, mol, dm, hermi):
        df, coarse_df = mf.with_df, self.grids['with_df']
        if df is not coarse_df and df._can_fit():
            coarse_df._coulomb, coarse_df.auxmol = df._coulomb, df.auxmol
        with lib.temporary_env(mf, **self.grids):
            coarse = mf._full_veff(mol, dm, hermi=hermi)
        if self.steps.begin():
            fine = mf._full_veff(mol, dm, hermi=hermi)
            self.correction = np.asarray(fine)-np.asarray(coarse), np.array(dm), _energy(fine, dm)-_energy(coarse, dm)
            return fine
        if self.correction is None:
            return coarse
        f0, d0, e0 = self.correction
        veff = lib.tag_array(np.asarray(coarse)+f0, **coarse.__dict__)
        veff.shift = e0 + np.vdot(f0, dm-d0) + _energy(coarse, dm) - _energy(veff, dm)
        return veff

    def converged(self, mf, envs):
        """The test of PySCF's SCF, which also plans the next step."""
        de, tol, gtol = abs(envs['e_tot']-envs['last_hf_e']), envs['conv_tol'], envs['conv_tol_grad']
        g = envs['norm_gorb']
        self.steps.plan(g, gtol, bool(de < tol and g < gtol))
        # The energy before may be from the coarse grids, so its change is a weak test, and the gradient has to pass too.
        ok = bool(self.steps.fine and de < 10*tol and g < gtol)
        self.steps.fine_next |= ok     # the extra step for a level shift
        return ok


def _energy(veff, dm):
    """Two-electron and exchange-correlation energy that PySCF takes from veff."""
    return veff.ecoul+veff.exc if hasattr(veff, 'exc') else np.vdot(veff, dm)*.5


class _GridKSCF:
    __name_mixin__ = 'GridK'
    _keys = {'two_grids', 'check_convergence'}
    _two = None  # state of the running SCF

    def scf(self, dm0=None, **kwargs):
        # A test of convergence from elsewhere, such as that of smearing, would end the SCF on the coarse grids,
        # and PySCF's own change of the grid level needs the steps in its order.
        two = None
        if (self.two_grids and self.max_cycle > 0 and self.check_convergence is None
                and self.with_df.grids_level_i == self.with_df.grids_level_f):
            two = _TwoGrids(self)
        if two is None or not two.useful:
            return super().scf(dm0, **kwargs)
        callback = self.callback

        def call(envs):  # what it computes is not a step of the SCF
            with lib.temporary_env(self, _two=None):
                callback(envs)
        # PySCF's extra step after convergence takes a level shift out of the orbital energies. Without one it would only
        # repeat the last step, which is on the fine grids already.
        with lib.temporary_env(self, _two=two, DIIS=_DIIS if self.DIIS is scf.diis.CDIIS else self.DIIS, conv_check=bool(self.level_shift),
                               check_convergence=lambda envs: two.converged(self, envs),
                               callback=call if callable(callback) else None):
            super().scf(dm0, **kwargs)
        return self.e_tot

    kernel = lib.alias(scf, alias_name='kernel')

    def _finalize(self):
        two = self._two
        if two is not None and not self.converged and not two.steps.fine:
            with lib.temporary_env(self, _two=None):  # out of cycles: an energy of the grids asked for
                self.e_tot = self.energy_tot(self.make_rdm1())
        return super()._finalize()

    def get_veff(self, mol=None, dm=None, dm_last=None, vhf_last=None, hermi=1):
        if self._two is None:
            return self._full_veff(mol, dm, dm_last, vhf_last, hermi)
        return self._two.veff(self, self.mol if mol is None else mol, self.make_rdm1() if dm is None else dm, hermi)

    def _full_veff(self, mol=None, dm=None, dm_last=None, vhf_last=None, hermi=1):
        self.with_df.conv_tol = self.conv_tol
        return super().get_veff(mol, dm, dm_last, vhf_last, hermi)

    def energy_elec(self, dm=None, h1e=None, vhf=None):
        e, e2 = super().energy_elec(dm, h1e, vhf)
        shift = getattr(vhf, 'shift', 0.)
        return e+shift, e2+shift

    def nuc_grad_method(self):
        # PySCF replaces the gradient of the object that was converted, so refuse if that one was special
        mro = type(self).__mro__
        for c in mro[mro.index(sgx._SGXHF)+1:]:
            if 'nuc_grad_method' in vars(c) and c.__module__ not in _PLAIN:
                raise NotImplementedError(f'gradient of {c.__name__} with gridk; if it adds a solvent or point '
                                          'charges, call cosx() first and add them to its result')
        from . import grad
        return grad.make(self)

    Gradients = nuc_grad_method

    def undo_sgx(self):
        mf = lib.view(self, lib.drop_class(self.__class__, _GridKSCF)).undo_sgx()
        if isinstance(mf, scf.hf.KohnShamDFT):
            mf._numint = xc.replace(mf._numint, xc.NumInt, dft.numint.NumInt)
        del mf.two_grids
        for name in ('check_convergence', 'DIIS'):  # left by scf(); PySCF would warn about the first
            if getattr(mf, name) is getattr(type(mf), name):
                mf.__dict__.pop(name, None)
        return mf

    def newton(self):
        raise NotImplementedError('second-order SCF with gridk')


class _GridKKS(_GridKSCF):
    """Range-separated functionals: one pass for the short- and long-range exchange."""

    def _full_veff(self, mol=None, dm=None, dm_last=None, vhf_last=None, hermi=1):
        omega, long, short = self._numint.rsh_and_hybrid_coeff(self.xc, spin=self.mol.spin)
        if long == short or long == 0 or short == 0 or hermi != 1:
            return super()._full_veff(mol, dm, dm_last, vhf_last, hermi)
        with self.with_df.combined(omega, short, long):
            return super()._full_veff(mol, dm, dm_last, vhf_last, hermi)


def cosx(mf, level=1, auxbasis=None, tol=1e-9, two_grids=True):
    """Return a copy of mf that builds J (by density fitting) and K (on a grid) with gridk.

    level: grid for K, 0 to 4: one of gridk for 1, and those of PySCF's SGX for the others.
    two_grids: take most SCF steps on coarse grids, for K and the functional, and the last one on those asked for.
    """
    if not isinstance(mf, scf.hf.SCF):
        raise TypeError('an SCF object is needed')
    if isinstance(mf, (ghf.GHF, dhf.DHF, _CIAH_SOSCF)):
        raise NotImplementedError('gridk supports restricted and unrestricted SCF without newton()')
    mf = sgx.sgx_fit(mf, auxbasis=auxbasis, pjs=True)
    mf.with_df = _gridk(mf, mf.with_df._auxbasis, level, tol)
    mf.two_grids = two_grids
    if isinstance(mf, scf.hf.KohnShamDFT):
        mf._numint = xc.replace(mf._numint, dft.numint.NumInt, xc.NumInt)
    # Full builds: with increments, the dropped terms of successive steps add up and slow convergence.
    mf.rebuild_nsteps = 1
    if isinstance(mf, _GridKSCF):
        return mf
    mixin = _GridKKS if isinstance(mf, scf.hf.KohnShamDFT) else _GridKSCF
    return lib.set_class(mf, (mixin, mf.__class__))
