"""Forces on the GPU, for the energies of scf.py. The terms are those of gridk/grad.py.

The occupied orbitals give every density matrix here as a product of two thin ones, so all products are in double
precision. Basis functions and their derivatives are computed for a few blocks of points at a time and not kept.
"""
import numpy as np
import torch

from .. import grad
from ..engine import BLK, _shell_atoms
from .basis import F32, F64, make_room
from .library import Charges
from .scf import J_SPLIT, K_SPLIT, Clock

_SECOND = ((4, 5, 6), (5, 7, 8), (6, 8, 9))  # place of each second derivative in the tables of Basis


def _sum_by(atoms, x, natm):
    out = torch.zeros((natm, x.shape[-1]), dtype=F64, device=x.device)
    return out.index_add_(0, torch.as_tensor(atoms, device=x.device), x).cpu().numpy()


def electrostatic(cou, dm, split, clock):
    """Derivative of the Coulomb energy and of the attraction by the nuclei, at fixed dm."""
    mol, aux, out = cou.mol, cou.aux, np.zeros((cou.mol.natm, 3))
    make_room(cou.dev, 2*cou.fit.bytes)
    d = cou.cartesian(dm)
    c = cou.coefficients(d, split)
    fo, fx = Charges(cou.lib, cou.shells, cou.nc, cou.both).force(d, np.append(cou.aux_c2s @ c, -mol.atom_charges()), split)
    np.add.at(out, _shell_atoms(mol), fo)
    np.add.at(out, np.append(_shell_atoms(aux), np.arange(mol.natm)), fx)
    clock('J')
    for i, (s0, s1, p, q) in enumerate(aux.aoslice_by_atom()):
        if s1 > s0:
            v = aux.intor('int2c2e_ip1', comp=3, shls_slice=(s0, s1, 0, aux.nbas))
            out[i] += (v @ c) @ c[p:q]
    clock('fitting metric on the CPU')
    return out


def exchange(ex, c, grids, ao_atom, split, clock, blocks=64):
    """Derivative of Tr(K D) for D = 2 c c^T at fixed D, except for that of the analytic overlap S in the fit. That part
    is -sum (dS) (u v^T+v u^T), and (u, v) are returned."""
    eng, basis, dev, group, nc = ex.eng, ex.tables.basis, ex.dev, ex.group, ex.nc
    ex.tables.drop()
    natm, n, nblk = eng.mol.natm, len(c), eng.nblk
    left, right = 2*ex.proj @ c, ex.c2s[0] @ c
    fao, acc = torch.zeros((n, 3), dtype=F64, device=dev), torch.zeros_like(c)
    fsh, f1 = np.zeros((ex.pairs.nsh, 3)), np.empty((ex.pairs.nsh, 3))
    e, gp = torch.zeros(nblk*BLK, dtype=F64, device=dev), torch.zeros((nblk*BLK, 3), dtype=F64, device=dev)
    w_all = ex.w.ravel()

    def points(i):
        x, ix = basis(ex.tables.batches[i][0], 1)
        s = slice(i*group*BLK, i*group*BLK+x.shape[1])
        return s, x, w_all[s], torch.as_tensor(ix, device=dev)

    def move(s, x, w, ix, h, sign):
        """Both ends of 2 w h_gi phi_i: the function and the point."""
        d = x[1:]*(2*sign*w[:, None]*h)
        fao.index_add_(0, ix, -d.sum(1).T)
        gp[s] += d.sum(2).T
    # the kernels need 4 doubles and a float for each function of each point, and three doubles for each shell
    blocks = min(blocks, max(1, ex.chunk//group)*group, nblk)
    size = blocks*BLK*(20*nc+24*ex.pairs.nsh)
    make_room(dev, size)
    F, G = (torch.empty((blocks, nc, BLK), dtype=F64, device=dev) for _ in range(2))
    gR, wmax = np.empty((blocks, 3, BLK)), np.empty(blocks)
    for b0 in range(0, nblk, blocks):
        b1, parts = min(b0+blocks, nblk), []
        for i in range(b0//group, (b1+group-1)//group):
            s, x, w, ix = points(i)
            k = slice(i*group-b0, min((i+1)*group, b1)-b0)
            F[k] = (right @ (x[0] @ left[ix]).T).reshape(nc, -1, BLK).transpose(0, 1)
            wmax[k] = (x.abs().amax((0, 2))*w.abs()).reshape(-1, BLK).amax(1).cpu().numpy() if len(ix) else 0
            parts.append((k, s, x, w, ix))
        make_room(dev, size)
        clock('K products')
        ex.pairs(b0, b1, F, G, wmax, split, gR, f1)
        clock('K integrals')
        fsh += f1
        s = slice(b0*BLK, b1*BLK)
        gp[s] -= torch.as_tensor(gR[:b1-b0], device=dev).transpose(1, 2).reshape(-1, 3)*w_all[s, None]
        e[s] = (F[:b1-b0]*G[:b1-b0]).sum(1).ravel()
        for k, s, x, w, ix in parts:
            g = G[k].transpose(0, 1).reshape(nc, -1).T @ right
            acc[ix] += (x[0]*w[:, None]).T @ g
            move(s, x, w, ix, g @ left[ix].T, 1)
        clock('K products')
    del F, G
    u, v = torch.cholesky_solve(acc, ex.chol.to(dev)), 2*ex.proj @ c-c
    for i in range(len(ex.tables)):
        s, x, w, ix = points(i)
        a, b = u[ix], v[ix]
        h = (x[0] @ a) @ b.T+(x[0] @ b) @ a.T
        e[s] -= (h*x[0]).sum(1)
        move(s, x, w, ix, h, -1)
    clock('K fit')
    use = np.flatnonzero(eng.w.ravel())
    at, own = torch.as_tensor(use, device=dev), eng.owner.ravel()[use]
    out = _sum_by(own, gp[at], natm)+_sum_by(ao_atom, fao, natm)
    np.add.at(out, _shell_atoms(eng.mol), fsh)
    out += grad.weight_response(grids, eng.R.transpose(0, 2, 1).reshape(-1, 3)[use], eng.w.ravel()[use], own, e[at].cpu().numpy())
    clock('grid weights on the CPU')
    return out, (u, 2*c)


def functional(xc, cs, factor, ao_atom, natm, clock, T, grids=None):
    """Derivative of the exchange-correlation energy. Without grids, its points and weights stay, which is PySCF's default. T: the number type of the products."""
    xc.tables.drop()
    basis, nc, at = xc.tables.basis, xc.functional.components, 0
    fao = torch.zeros((basis.nao, 3), dtype=F64, device=basis.dev)
    e, gp = torch.zeros_like(xc.w), torch.zeros((len(xc.w), 3), dtype=F64, device=basis.dev)
    for xyz, _ in xc.tables.batches:
        for part in np.array_split(xyz, max(1, len(xyz)//512)):
            x, ix = basis(part, 2 if nc > 1 else 1, T)
            ix = torch.as_tensor(ix, device=basis.dev)
            f = [x[:4] @ c[ix].to(T) for c in cs]
            rho = torch.stack([torch.cat([factor*torch.einsum('xgi,gi->xg', y, y[0]), factor/2*(y[1:]**2).sum((0, 2))[None]]) for y in (z.to(F64) for z in f)])
            rho[:, 1:4] *= 2
            s = slice(at, at+len(part))
            e[s], v = xc.functional(rho[:, :nc])
            v = (v*xc.w[s]).to(T)
            at += len(part)
            for c, y, p in zip(cs, f, v):
                o = c[ix].to(T).T
                d, q = y[0] @ o, torch.einsum('xg,xgi->gi', p[:4], y[:min(nc, 4)]) @ o
                dy = [p[4, :, None]*(y[1+j] @ o)/2 for j in range(3)] if nc == 5 else None
                for k in range(3):
                    t = x[1+k]*q
                    if nc > 1:
                        t += sum(p[1+j, :, None]*x[_SECOND[k][j]] for j in range(3))*d
                    if nc == 5:
                        t += sum(x[_SECOND[k][j]]*dy[j] for j in range(3))
                    fao[:, k].index_add_(0, ix, -2*factor*t.sum(0, dtype=F64))
                    if grids is not None:  # moving a point is moving all functions the other way
                        gp[s, k] += 2*factor*t.sum(1, dtype=F64)
    clock('XC')
    out = _sum_by(ao_atom, fao, natm)
    if grids is not None:
        own = grids.atm_idx[xc.index]
        out += _sum_by(own, gp, natm)+grad.weight_response(grids, grids.coords[xc.index], grids.weights[xc.index], own, e.cpu().numpy())
        clock('XC grid weights on the CPU')
    return out


def gradient(dev, cs, fs, grid_response, log=print):
    """Derivative of the energy without the repulsion of the nuclei for each atom, from a Device, the occupied orbitals of each spin and their Fock matrices.
    grid_response: with the motion of the grid of the functional."""
    mol, clock = dev.mol, Clock(dev.dev)
    ao_atom = np.repeat(np.arange(mol.natm), np.diff(mol.aoslice_by_atom()[:, 2:])[:, 0])
    dm = dev.factor*sum(c @ c.T for c in cs)
    w = dev.factor*sum(c @ (c.T @ f @ c) @ c.T for c, f in zip(cs, fs))
    out = electrostatic(dev.coulomb, dm, J_SPLIT*dev.tight, clock)
    for c in cs if dev.exchange else ():
        k, (u, v) = exchange(dev.exchange, c, dev.k_grids, ao_atom, K_SPLIT*dev.tight, clock)
        scale = dev.scale*dev.factor/8
        out -= k*scale
        w += (u @ v.T+v @ u.T)*(scale/2)
    if dev.integration:
        out += functional(dev.integration, cs, dev.factor, ao_atom, mol.natm, clock, F32 if dev.tight == 1 else F64,
                          dev.grids if grid_response else None)
    one = torch.stack([(torch.as_tensor(s, device=dm.device)*w).sum(1)-(torch.as_tensor(t, device=dm.device)*dm).sum(1)
                       for s, t in zip(mol.intor('int1e_ipovlp', comp=3), mol.intor('int1e_ipkin', comp=3))], 1)
    out += 2*_sum_by(ao_atom, one, mol.natm)
    if mol.has_ecp():
        out += _pseudopotentials(mol, dm.cpu().numpy())
    clock('one-electron on the CPU')
    log(f'forces {clock}')
    return out


def _pseudopotentials(mol, dm):
    out = np.zeros((mol.natm, 3))
    whole = np.einsum('xij,ij->ix', mol.intor('ECPscalar_ipnuc', comp=3), dm)
    for i, (_, _, p, q) in enumerate(mol.aoslice_by_atom()):
        out[i] -= 2*whole[p:q].sum(0)
    for i in set(mol._ecpbas[:, 0]):
        with mol.with_rinv_at_nucleus(i):
            out[i] += 2*np.einsum('xij,ij->x', mol.intor('ECPscalar_iprinv', comp=3), dm)
    return out
