"""Optimise a geometry to convergence: opt.py molecule.json functional basis outdir [cosx level] [xc grid level] [hessian.txt]

Every step is saved in outdir, and a second call continues from the last one.
"""
import json
import os
import sys
import time

import geometric
import geometric.molecule
import numpy as np
from pyscf import gto, lib

from gridk import cosx

path, xc, basis, out = sys.argv[1:5]
level, xc_level = (int(x) for x in (sys.argv[5:7]+['1', '1'])[:2])
os.makedirs(out, exist_ok=True)
log, chk = os.path.join(out, 'steps.jsonl'), os.path.join(out, 'scf.chk')
mol = gto.loads(open(path).read())
mol = gto.M(atom=[(mol.atom_symbol(i), mol.atom_coord(i)) for i in range(mol.natm)], unit='B', basis=basis, charge=mol.charge, spin=mol.spin, verbose=0)
done = [json.loads(x) for x in open(log)] if os.path.exists(log) else []
if done:
    mol.set_geom_(np.array(done[-1]['x']), unit='B')


def make(mol):
    mf = mol.KS(xc=xc)
    mf.grids.level, mf.chkfile = xc_level, chk
    mf = cosx(mf, level=level)
    mf.conv_tol, mf.conv_tol_grad = 1e-8, 1e-5
    return mf


class Engine(geometric.engine.Engine):
    def __init__(self):
        m = geometric.molecule.Molecule()
        m.elem, m.xyzs = [mol.atom_pure_symbol(i) for i in range(mol.natm)], [mol.atom_coords()*lib.param.BOHR]
        super().__init__(m)
        self.dm = None

    def calc_new(self, coords, dirname):
        if done and 'g' in done[-1] and abs(coords-np.ravel(done[-1]['x'])).max() < 1e-6:  # where the last call stopped
            return {'energy': done[-1]['e'], 'gradient': np.ravel(done[-1]['g'])}
        mol.set_geom_(coords.reshape(-1, 3), unit='B')
        mf, t0 = make(mol), time.perf_counter()
        dm0 = self.dm if self.dm is not None else (mf.init_guess_by_chkfile(chk) if done else None)
        e = mf.kernel(dm0)
        assert mf.converged
        t1, t = time.perf_counter(), {}
        self.dm, g = mf.make_rdm1(), mf.nuc_grad_method()
        g.grid_response = True
        jk = mf.with_df.jk_force

        def timed(*a):
            t2 = time.perf_counter()
            r = jk(*a)
            t['jk'] = time.perf_counter()-t2
            return r
        mf.with_df.jk_force = timed
        de = g.kernel()
        r = dict(e=e, gmax=float(abs(de).max()), cycles=mf.cycles, scf=t1-t0, force=time.perf_counter()-t1, jk_force=t['jk'], g=de.tolist(), x=mol.atom_coords().tolist())
        with open(log, 'a') as f:
            f.write(json.dumps(r)+'\n')
        print(len(open(log).readlines()), '%.8f %.1e %d cycles, SCF %.0f s, force %.1f s (J and K %.1f s)' % tuple(r[k] for k in list(r)[:-2]), flush=True)
        return {'energy': e, 'gradient': de.ravel()}


start = time.perf_counter()
hess = {'hessian': 'file:'+sys.argv[7]} if len(sys.argv) > 7 else {}  # starting Hessian in Hartree/bohr^2, from any cheap method
r = geometric.optimize.run_optimizer(customengine=Engine(), input=os.path.join(out, 'opt'), prefix=os.path.join(out, 'opt'), maxiter=200,
                                     coordsys='dlc', subfrctor=2, **hess)  # a DFT grid is not invariant to rotation: keep the molecule from turning
print('converged', len(r), 'steps %.0f s' % (time.perf_counter()-start))
