"""gridk on one NVIDIA GPU, in mixed precision. It needs PyTorch, and nvcc from the CUDA toolkit on first use.

>>> from gridk.cuda import cosx
>>> mf = cosx(dft.RKS(mol, xc='wb97x'))
>>> mf.kernel()
>>> mf.nuc_grad_method().kernel()
"""
import numpy as np
from pyscf import lib
from pyscf.dft import rks, uks
from pyscf.lib import logger
from pyscf.scf import hf, uhf

from ..pyscf_plugin import cosx as _cosx
from ..xc import weights_known

__all__ = ['cosx']
_KINDS = {hf.RHF, uhf.UHF, rks.RKS, uks.UKS}


def _check(mf):
    """Refuse what the code for the GPU would not notice."""
    if isinstance(mf, _OnGPU):  # classes put in front later; those that only combine others have no functions
        mro = type(mf).__mro__
        extra = [c.__name__ for c in mro[:mro.index(_OnGPU)] if not issubclass(c, lib.SinglePointScanner) and any(map(callable, vars(c).values()))]
    else:
        extra = [] if type(mf) in _KINDS else [type(mf).__name__]
    if extra:
        raise NotImplementedError(f'{", ".join(extra)} on the GPU; use RHF, UHF, RKS or UKS without other additions')
    changed = [k for k in vars(mf) if k != 'get_init_guess' and callable(getattr(type(mf), k, None))]
    changed += [k for k in ('level_shift', 'damp', 'diis_damp', 'check_convergence') if getattr(mf, k, None)]
    if changed or not mf.diis:
        raise NotImplementedError(f'an SCF with its own {", ".join(changed) or "diis"} on the GPU')


class _OnGPU:
    """SCF and forces run on the GPU. Everything else is that of gridk's object for the CPU."""

    __name_mixin__ = 'CUDA'
    _keys = {'device', 'gpu_memory'}
    _gpu = None      # the molecule on the device
    _solution = None  # mo_coeff, and the occupied orbitals and Fock matrices on the device

    def scf(self, dm0=None, **kwargs):
        from .scf import Device
        from .prepare import partition_on, projection_on
        _check(self)
        if not self.with_df.fit_ovlp:
            raise NotImplementedError('K without the fit of the overlap on the GPU')
        log = logger.new_logger(self)
        self.dump_flags()
        with partition_on(self.device):  # the grid for K
            self.build(self.mol)
        self._solution = self._gpu = None  # free the device first
        d = self._gpu = Device(self, self.device, self.gpu_memory)
        if dm0 is None:
            with projection_on(self.mol, d.orbitals.x):
                dm0 = self.get_init_guess(self.mol, self.init_guess)
            d.clock('initial guess')
        self.e_tot, self.converged, cs, fs = d.scf(dm0, self.conv_tol, self.conv_tol_grad, self.max_cycle, log.info)
        for wanted, name in ((self.do_disp, 'dispersion'), (self.do_gcp, 'gcp')):
            if wanted():
                self.scf_summary[name] = getattr(self, 'get_'+name)()
                self.e_tot += self.scf_summary[name]
        d.clock('last')
        e, c = zip(*(d.orbitals.all(f) for f in fs))
        d.clock('eigen')
        log.info('SCF on the GPU %s', d.clock)
        e, c = [x.cpu().numpy() for x in e], [x.cpu().numpy() for x in c]
        occ = [np.where(np.arange(len(x)) < n, float(d.factor), 0.) for x, n in zip(e, d.nocc)]
        self.mo_energy, self.mo_coeff, self.mo_occ = (x[0] if d.factor == 2 else np.array(x) for x in (e, c, occ))
        if self.max_cycle > 0:  # otherwise the density is the initial guess, not one of orbitals
            self._solution = self.mo_coeff, cs, fs
        self.dump_chk(vars(self))
        self._finalize()
        return self.e_tot

    kernel = lib.alias(scf, alias_name='kernel')

    def reset(self, mol=None):
        self._gpu = self._solution = None
        return super().reset(mol)

    def undo_sgx(self):
        mf = lib.view(self, lib.drop_class(type(self), _OnGPU)).undo_sgx()
        for k in ('_gpu', '_solution', 'device', 'gpu_memory'):
            mf.__dict__.pop(k, None)
        return mf

    def nuc_grad_method(self):
        g = super().nuc_grad_method()
        return lib.set_class(g, (_GradientsOnGPU, type(g)))

    Gradients = nuc_grad_method


class _GradientsOnGPU:
    __name_mixin__ = 'CUDA'

    def grad_elec(self, mo_energy=None, mo_coeff=None, mo_occ=None, atmlst=None):
        mf = self.base
        _check(mf)
        response = getattr(self, 'grid_response', False) and hasattr(mf, 'xc')
        if (mf._solution is None or mo_coeff is not None and mo_coeff is not mf._solution[0]
                or getattr(self, 'grids', None) is not None or response and not weights_known(mf._gpu.grids)):
            return super().grad_elec(mo_energy, mo_coeff, mo_occ, atmlst)
        from .grad import gradient
        de = gradient(mf._gpu, *mf._solution[1:], response, logger.new_logger(self).info)
        return de if atmlst is None else de[atmlst]


def cosx(mf, level=1, auxbasis=None, tol=1e-9, device='cuda', gpu_memory=None, two_grids=True):
    """mf, a restricted or unrestricted Hartree-Fock or Kohn-Sham object of PySCF, with SCF and forces on the GPU.

    level, auxbasis, tol and two_grids are those of gridk.cosx; the coarse grid is for K only. gpu_memory: GiB to use at
    most, as far as tables can be computed again instead of kept. device='cpu' runs the same code without a GPU, for tests."""
    if isinstance(mf, _OnGPU):
        raise NotImplementedError('the object is one for the GPU already; change it, or start from undo_sgx()')
    _check(mf)
    new = _cosx(mf, level, auxbasis, tol, two_grids)
    new = lib.set_class(new, (_OnGPU, type(new)))
    new.device, new.gpu_memory = device, gpu_memory
    return new
