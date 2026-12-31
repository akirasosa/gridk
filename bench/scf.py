"""Time a whole SCF: scf.py molecule.json functional gridk|pyscf|df level [xc_grid_level [chkfile]]"""
import sys
import time

from pyscf import gto, lib
from pyscf.sgx import sgx

from gridk import cosx

path, xc, how, level = sys.argv[1:5]
mol = gto.loads(open(path).read())
mol.verbose = 0
mf = mol.KS(xc=xc) if xc != 'hf' else mol.HF()
if xc != 'hf':
    mf.grids.level = int(sys.argv[5]) if len(sys.argv) > 5 else 1
if how == 'gridk':
    mf = cosx(mf, level=int(level))
elif how == 'pyscf':
    mf = sgx.sgx_fit(mf, pjs=True)
    mf.with_df.grids_level_i = mf.with_df.grids_level_f = int(level)
else:
    mf = mf.density_fit()
mf.conv_tol, mf.max_cycle = 1e-6, 40
spent = {'j': 0., 'k': 0.}
if how != 'df':
    get_jk = type(mf.with_df).get_jk

    def timed(self, dm, hermi=1, vhfopt=None, with_j=True, with_k=True, *a, **kw):
        t0 = time.perf_counter()
        vj = get_jk(self, dm, hermi, vhfopt, True, False, *a, **kw)[0] if with_j else None
        t1 = time.perf_counter()
        vk = get_jk(self, dm, hermi, vhfopt, False, True, *a, **kw)[1] if with_k else None
        spent['j'] += t1-t0
        spent['k'] += time.perf_counter()-t1
        return vj, vk
    type(mf.with_df).get_jk = timed
start = time.perf_counter()
mf.callback = lambda e: print(e['cycle'], '%.8f %.1e %.0fs' % (e['e_tot'], e['norm_gorb'], time.perf_counter()-start), flush=True)
dm = None
if len(sys.argv) > 6:  # restart from a checkpoint file
    mf.chkfile = sys.argv[6]
    dm = mf.init_guess_by_chkfile(sys.argv[6])
mf.kernel(dm)
print(path.split('/')[-1], how, xc, 'atoms', mol.natm, 'nao', mol.nao, 'threads', lib.num_threads(), 'converged', mf.converged,
      'E %.8f' % mf.e_tot, 'total %.1f' % (time.perf_counter()-start), 'J %.1f K %.1f' % (spent['j'], spent['k']), flush=True)
