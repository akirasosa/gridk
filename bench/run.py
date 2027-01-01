"""Time gridk against PySCF on drug molecules.

    python bench/run.py k ibuprofen --compare            one build of K
    python bench/run.py j ibuprofen --compare            one build of J by density fitting
    python bench/run.py scf ibuprofen --xc wb97x         a whole SCF
    python bench/run.py scf ibuprofen --xc wb97x --with df

Molecules: paracetamol (20 atoms), ibuprofen (33), erlotinib (52), imatinib (68), paclitaxel (113)
and rapamycin (144), or the path of an xyz file.
"""
import argparse
import os
import time

from pyscf import df, gto
from pyscf.sgx import sgx

import gridk
from gridk.coulomb import Coulomb

MOLECULES = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'molecules')


def pyscf_sgx(mf, level):
    mf = sgx.sgx_fit(mf, pjs=True)
    mf.with_df.grids_level_i = mf.with_df.grids_level_f = level
    return mf


def shortest(f, repeat):
    """Shortest wall time of f in seconds, and its result."""
    times = []
    for _ in range(repeat):
        t = time.perf_counter()
        r = f()
        times.append(time.perf_counter()-t)
    return min(times), r


def bench_k(mol, a):
    # orbitals in a superposition of atomic potentials: a realistic density without an SCF
    dm = mol.RKS().get_init_guess(key='vsap')
    mf = gridk.cosx(mol.HF(), level=a.level, tol=a.tol).build()
    mf.with_df._engine(0)  # set up outside the timing
    t, k = shortest(lambda: mf.with_df.get_jk(dm, with_j=False)[1], a.repeat)
    print(f'gridk K {t:.2f} s', flush=True)
    if a.compare:
        ref = pyscf_sgx(mol.HF(), a.level).build()
        t, k2 = shortest(lambda: ref.with_df.get_jk(dm, with_j=False)[1], a.repeat)
        print(f'PySCF seminumerical K {t:.2f} s, largest difference {abs(k-k2).max():.1e}')


def bench_j(mol, a):
    dm = mol.RKS().get_init_guess(key='vsap')
    aux = df.make_auxmol(mol, df.make_auxbasis(mol))
    engine = Coulomb(mol, aux)
    t, j = shortest(lambda: engine.get_j(dm), a.repeat)
    print(f'gridk J {t:.2f} s', flush=True)
    if a.compare:
        ref = pyscf_sgx(mol.HF(), a.level).build()
        ref.with_df.auxbasis = aux.basis
        t, j2 = shortest(lambda: ref.with_df.get_jk(dm, with_k=False)[0], a.repeat)
        print(f'PySCF J {t:.2f} s, largest difference {abs(j-j2).max():.1e}')


def bench_scf(mol, a):
    if a.xc == 'hf':
        mf = mol.HF()
    else:
        mf = mol.KS(xc=a.xc)
        mf.grids.level = a.xc_level
    if a.method == 'gridk':
        mf = gridk.cosx(mf, level=a.level, tol=a.tol, two_grids=not a.one_grid)
    elif a.method == 'sgx':
        mf = pyscf_sgx(mf, a.level)
    else:
        mf = mf.density_fit()
    if a.chkfile:
        mf.chkfile = a.chkfile
        if os.path.exists(a.chkfile):
            mf.init_guess = 'chkfile'
    spent = {'J': 0., 'K': 0., 'XC': 0.}

    def timed(owner, name, part):
        f = getattr(owner, name)

        def g(*args, **kw):
            t = time.perf_counter()
            try:
                return f(*args, **kw)
            finally:
                spent[part] += time.perf_counter()-t
        setattr(owner, name, g)
    if a.method == 'gridk':
        timed(Coulomb, 'get_j', 'J')
        timed(gridk.Engine, 'get_k', 'K')
    if a.xc != 'hf':
        timed(mf._numint, 'nr_rks', 'XC')
    start = time.perf_counter()
    mf.callback = lambda e: print(f"{e['cycle']+1:3d} {e['e_tot']:.8f} gradient {e['norm_gorb']:.1e} "
                                  f"{time.perf_counter()-start:.0f} s", flush=True)
    mf.conv_tol, mf.max_cycle = a.conv_tol, a.max_cycle
    mf.kernel()
    print(f'{a.method} {a.xc}: converged {mf.converged}, E {mf.e_tot:.8f}, {time.perf_counter()-start:.1f} s'
          + ''.join(f', {k} {t:.1f}' for k, t in spent.items() if t))
    if a.forces:
        g = mf.nuc_grad_method()
        if a.xc != 'hf':
            g.grid_response = True
        print(f'forces {shortest(g.kernel, 1)[0]:.1f} s')


p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument('what', choices=['k', 'j', 'scf'])
p.add_argument('molecule')
p.add_argument('--basis', default='def2-tzvpd')
p.add_argument('--level', type=int, default=1, help='grid level for K (default 1)')
p.add_argument('--tol', type=float, default=1e-9)
p.add_argument('--repeat', type=int, default=2, help='k and j: report the shortest of this many runs')
p.add_argument('--compare', action='store_true', help="k and j: also time PySCF's own code")
p.add_argument('--with', dest='method', choices=['gridk', 'sgx', 'df'], default='gridk', help='scf: method for J and K')
p.add_argument('--xc', default='wb97x', help='scf: functional, or hf')
p.add_argument('--forces', action='store_true', help='scf: also time the forces')
p.add_argument('--one-grid', action='store_true', help='scf: no coarse grids in the first steps')
p.add_argument('--xc-level', type=int, default=1, help='scf: PySCF grid level for the functional')
p.add_argument('--conv-tol', type=float, default=1e-6)
p.add_argument('--max-cycle', type=int, default=50)
p.add_argument('--chkfile', help='scf: write a checkpoint here, and start from it if it exists')

if __name__ == '__main__':
    a = p.parse_args()
    path = a.molecule if a.molecule.endswith('.xyz') else os.path.join(MOLECULES, a.molecule+'.xyz')
    mol = gto.M(atom=path, basis=a.basis, verbose=0)
    print(f'{os.path.basename(path)[:-4]}: {mol.natm} atoms, {mol.nao} functions, {gridk.num_threads()} threads, {gridk.isa()}', flush=True)
    {'k': bench_k, 'j': bench_j, 'scf': bench_scf}[a.what](mol, a)
