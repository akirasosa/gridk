"""The parts of PySCF's preparation of an SCF that grow with the cube of the molecule, done on the device."""
from contextlib import contextmanager

import numpy as np
import torch
from pyscf.dft import gen_grid, radi
from pyscf.gto.mole import intor_cross
from pyscf.scf import addons

from .basis import F32, F64, free_memory


class Partition:
    """Weights of the atoms at points of space, by Becke, or by Laqua, Kussmann and Ochsenfeld."""

    def __init__(self, mol, adjust, lko, dev):
        n, r = mol.natm, torch.as_tensor(mol.atom_coords(), device=dev)
        self.lko, self.r, self.own = lko, r, torch.eye(n, dtype=torch.bool, device=dev)
        s = torch.cdist(r, r)
        if lko:  # distances saturate at 5 bohr
            s = 5*(1-torch.exp(-sum((s/5)**m/m for m in range(1, 13))))
        shift = np.zeros((n, n)) if adjust is None else np.array([[adjust(i, j, 0.) for j in range(n)] for i in range(n)], dtype=float)
        self.tables = {t: ((1/(s+self.own)).to(t), torch.as_tensor(shift, device=dev).to(t)) for t in (F32, F64)}
        self.step = int(min(4096, max(32, min(2**31, free_memory(dev)/2)//(32*n*n))))

    def cells(self, d, rows, dtype):
        """Products over all atoms k of the cell functions of the atoms in rows, for points at distances d from the atoms."""
        over, shift = (x[rows] for x in self.tables[dtype])
        m = (d[:, rows, None]-d[:, None]).to(dtype)*over
        if self.lko:
            m = m.clamp(-1, 1)
        # 1-f and 1+f instead of f, whose rounding error is large beside 1-f near the end
        lo, hi = (1-m)*(1-shift*(1+m)), (1+m)*(1+shift*(1-m))
        for _ in range(3):
            lo, hi = lo*lo*(1+hi)/2, hi*hi*(1+lo)/2
        p = torch.where(self.own[rows], 1., lo/2).prod(-1)
        if self.lko:
            p = p*(d[:, rows] < d.amin(1)[:, None]+5)
        return p

    def __call__(self, pts, atom):
        """The share of one atom at the points."""
        out = []
        for x in torch.as_tensor(pts, device=self.r.device).split(self.step):
            d = torch.cdist(x, self.r, compute_mode='donot_use_mm_for_euclid_dist')
            p = self.cells(d, slice(None), F32)
            p = p/p.sum(1, keepdim=True)
            use = p.amax(0) > 1e-13  # few atoms have a share here, and only they need double precision
            use[atom] = True
            rows = use.nonzero()[:, 0]
            p = self.cells(d, rows, F64)
            out.append(p[:, (rows == atom).nonzero()[0, 0]]/p.sum(1))
        return torch.cat(out).cpu().numpy()


@contextmanager
def replaced(owner, name, new):
    old = getattr(owner, name)
    setattr(owner, name, lambda *args, **kwargs: new(old, *args, **kwargs))
    try:
        yield
    finally:
        setattr(owner, name, old)


def partition_on(dev):
    """Within this, PySCF takes the weights of its grids from the device."""
    def get_partition(old, self, mol, tab=None, radii_adjust=None, atomic_radii=None, scheme=None, concat=True):
        if (tab is None or radii_adjust not in (None, radi.treutler_atomic_radii_adjust)
                or scheme not in (gen_grid.original_becke, gen_grid.becke_lko) or not concat):
            return old(self, mol, tab, radii_adjust, atomic_radii, scheme, concat)
        adjust = radii_adjust(mol, atomic_radii) if radii_adjust and atomic_radii is not None else None
        share, at = Partition(mol, adjust, scheme is gen_grid.becke_lko, dev), mol.atom_coords()
        parts = [(tab[mol.atom_symbol(i)][0]+at[i], tab[mol.atom_symbol(i)][1]) for i in range(mol.natm)]
        return np.vstack([x for x, _ in parts]), np.concatenate([w*share(x, i) for i, (x, w) in enumerate(parts)])
    return replaced(gen_grid.Grids, 'get_partition', get_partition)


def projection_on(mol, x):
    """Within this, PySCF projects its initial guess to the basis of mol with the orthonormal basis x on the device."""
    def project(old, mol1, mo1, mol2):
        if mol2 is not mol or np.ndim(mo1) != 2 or np.iscomplexobj(mo1):
            return old(mol1, mo1, mol2)
        b = torch.as_tensor(intor_cross('int1e_ovlp', mol2, mol1) @ mo1, device=x.device)
        return (x @ (x.T @ b)).cpu().numpy()
    return replaced(addons, 'project_mo_nr2nr', project)
