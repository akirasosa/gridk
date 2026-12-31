"""Use gridk for the Coulomb and exchange matrices of a PySCF SCF object."""
from contextlib import contextmanager

import numpy as np
from pyscf import lib, scf
from pyscf.scf import dhf, ghf
from pyscf.df.addons import make_auxmol
from pyscf.lib import logger
from pyscf.sgx import sgx
from pyscf.soscf.newton_ah import _CIAH_SOSCF

from .coulomb import LAUX, Coulomb
from .engine import Engine


class GridK(sgx.SGX):
    """PySCF's SGX object with J and K from gridk. J is integral-direct density fitting, as in PySCF."""

    _keys = {'tol'}

    def __init__(self, mol, auxbasis=None):
        super().__init__(mol, auxbasis)
        self.tol = 1e-9        # largest contribution to K that may be dropped, per shell pair and block
        self._engines, self._mix, self._coulomb = {}, None, None

    def build(self, level=None):
        self._engines, self._coulomb = {}, None
        return super().build(level)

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
        self._engines[op].thr = self.tol
        return self._engines[op]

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
        out = grad.coulomb(self._coulomb, sum(s[0] for s in spins))
        omega, long, short = mf._numint.rsh_and_hybrid_coeff(mf.xc, spin=self.mol.spin) if isinstance(mf, scf.hf.KohnShamDFT) else (0, 1, 1)
        if omega == 0:
            scale, op = short, (1., 0., 0.)
        elif short == 0:
            scale, op = long, (0., 1., omega)
        else:
            scale, op = short, (1., (long-short)/short, omega)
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


# modules whose SCF classes have no terms of their own in the gradient
_PLAIN = {'pyscf.'+m for m in ('scf.hf', 'scf.uhf', 'scf.rohf', 'dft.rks', 'dft.uks', 'dft.roks',
                               'dft.rks_symm', 'dft.uks_symm', 'df.df_jk')}


class _GridKSCF:
    __name_mixin__ = 'GridK'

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
        return lib.view(self, lib.drop_class(self.__class__, _GridKSCF)).undo_sgx()

    def newton(self):
        raise NotImplementedError('second-order SCF with gridk')


class _GridKKS(_GridKSCF):
    """Range-separated functionals: one pass for the short- and long-range exchange."""

    def get_veff(self, mol=None, dm=None, dm_last=None, vhf_last=None, hermi=1):
        omega, long, short = self._numint.rsh_and_hybrid_coeff(self.xc, spin=self.mol.spin)
        if long == short or long == 0 or short == 0 or hermi != 1:
            return super().get_veff(mol, dm, dm_last, vhf_last, hermi)
        with self.with_df.combined(omega, short, long):
            return super().get_veff(mol, dm, dm_last, vhf_last, hermi)


def cosx(mf, level=1, auxbasis=None, tol=1e-9):
    """Return a copy of mf that builds J (by density fitting) and K (on a grid) with gridk.

    level: PySCF's SGX grid level, 0 to 4.
    """
    if not isinstance(mf, scf.hf.SCF):
        raise TypeError('an SCF object is needed')
    if isinstance(mf, (ghf.GHF, dhf.DHF, _CIAH_SOSCF)):
        raise NotImplementedError('gridk supports restricted and unrestricted SCF without newton()')
    mf = sgx.sgx_fit(mf, auxbasis=auxbasis, pjs=True)
    old = mf.with_df
    df = GridK(old.mol, old._auxbasis)
    df.verbose, df.stdout, df.max_memory, df.tol = mf.verbose, mf.stdout, mf.max_memory, tol
    df.grids_level_i = df.grids_level_f = level
    df.optk = df.dfj = True
    mf.with_df = df
    # Full builds: with increments, the dropped terms of successive steps add up and slow convergence.
    mf.rebuild_nsteps = 1
    if isinstance(mf, _GridKSCF):
        return mf
    mixin = _GridKKS if isinstance(mf, scf.hf.KohnShamDFT) else _GridKSCF
    return lib.set_class(mf, (mixin, mf.__class__))
