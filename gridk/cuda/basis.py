"""Basis functions at grid points on the device, and the memory that may hold them."""
import numpy as np
import torch
from pyscf.gto.mole import cart2sph

F32, F64 = torch.float32, torch.float64


def free_memory(dev):
    """Bytes that torch can still allocate."""
    if dev == 'cpu':
        return 2**60
    return torch.cuda.mem_get_info()[0]+torch.cuda.memory_reserved()-torch.cuda.memory_allocated()


def make_room(dev, size):
    """Give memory that torch keeps without using it back to the driver if the library needs it."""
    if dev != 'cpu' and torch.cuda.mem_get_info()[0] < size+2**28:
        torch.cuda.empty_cache()


class Basis:
    """Basis functions, and their first and second derivatives, at grid points."""

    def __init__(self, mol, dev):
        self.dev, self.nao, self.parts = dev, mol.nao, []
        loc = mol.ao_loc_nr()
        for l in range(4):
            r, e, c, at = [], [], [], []
            for i in range(mol.nbas):
                if mol.bas_angular(i) == l:
                    co = mol._libcint_ctr_coeff(i)
                    for k in range(co.shape[1]):
                        keep = co[:, k] != 0
                        r.append(mol.bas_coord(i)), e.append(mol.bas_exp(i)[keep]), c.append(co[keep, k]), at.append(loc[i]+k*(2*l+1))
            if not r:
                continue
            n = max(map(len, e))
            powers = np.array([(x, y, l-x-y) for x in range(l, -1, -1) for y in range(l-x, -1, -1)])
            norm = np.sqrt((2*l+1)/(4*np.pi)) if l < 2 else 1.
            t = np.eye(2*l+1) if l < 2 else cart2sph(l, normalized='sp')
            # distance beyond which a shell is below 1e-10
            far = np.linspace(0, 40, 801)
            reach = [far[np.flatnonzero((abs(ci)[:, None]*np.exp(-ei[:, None]*far**2)).sum(0)*np.maximum(far, 1)**l > 1e-10)[-1]] for ei, ci in zip(e, c)]
            ec = np.array([[np.append(a, np.full(n-len(a), x)) for a in v] for v, x in ((e, 1.), (c, 0.))])
            ec[1] *= norm

            def to(a):
                return torch.as_tensor(np.asarray(a), device=dev)
            tables = {d: (to(ec).to(d), to(t).to(d)) for d in (F32, F64)}
            self.parts.append((l, to(np.array(r)), tables, np.array(at), np.array(reach), np.array(r), to(powers)))

    def __call__(self, xyz, deriv=0, dtype=F64):
        """[component][point, function] and the functions that reach these points. The components are the value,
        x, y, z, xx, xy, xz, yy, yz and zz, as far as deriv goes."""
        lo, hi, out, ix = xyz.min(0), xyz.max(0), [], []
        pts = torch.as_tensor(xyz, device=self.dev)
        for l, r, tables, at, reach, rh, powers in self.parts:
            s = np.flatnonzero(np.linalg.norm(np.maximum(0, np.maximum(lo-rh, rh-hi)), axis=1) < reach)
            if not len(s):
                continue
            k = torch.as_tensor(s, device=self.dev)
            d = pts[:, None]-r[k]
            (e, c), t = tables[dtype]
            a = -tables[F64][0][0][k]*(d*d).sum(-1)[..., None]
            g = a.to(dtype)
            g = torch.exp(g)*(1+(a-g).to(dtype))*c[k]  # the rounding error of a would be that of g times a
            d, e = d.to(dtype), e[k]
            rad = [(g*(-2*e)**i).sum(-1)[..., None] for i in range(deriv+1)]
            pw = [torch.zeros_like(d), torch.zeros_like(d), torch.ones_like(d)]  # from the power -2, whose factor is zero
            for _ in range(l):
                pw.append(pw[-1]*d)
            pw = torch.stack(pw, 2)                         # point, shell, power, direction
            f = [pw[..., powers[:, i]+2, i] for i in range(3)]
            f1 = [pw[..., powers[:, i]+1, i]*powers[:, i] for i in range(3)] if deriv else None
            mono = f[0]*f[1]*f[2]
            x = [mono*rad[0]]
            low = [f1[i]*f[(i+1) % 3]*f[(i+2) % 3] for i in range(3)] if deriv else ()
            for i in range(len(low)):
                x.append(mono*(d[..., i:i+1]*rad[1])+low[i]*rad[0])
            for i in range(3) if deriv > 1 else ():
                for j in range(i, 3):
                    di, dj = d[..., i:i+1], d[..., j:j+1]
                    if i == j:
                        m = pw[..., powers[:, i], i]*(powers[:, i]*(powers[:, i]-1))*f[(i+1) % 3]*f[(i+2) % 3]
                    else:
                        m = f1[i]*f1[j]*f[3-i-j]
                    x.append(m*rad[0]+(low[i]*dj+low[j]*di+(mono if i == j else 0))*rad[1]+mono*(di*dj*rad[2]))
            x = torch.stack(x)                              # component, point, shell, Cartesian
            out.append((x @ t).reshape(len(x), len(pts), -1)), ix.append((at[s][:, None]+np.arange(2*l+1)).ravel())
        if not out:
            return torch.zeros(((1, 4, 10)[deriv], len(pts), 0), dtype=dtype, device=self.dev), np.zeros(0, int)
        return torch.cat(out, -1), np.concatenate(ix)


class Tables:
    """Basis functions of many groups of neighbouring points. They are kept as long as more than `spare` bytes stay
    free, and computed again each time otherwise.

    batches: for each, the points [number, 3] and the lengths of the groups that they consist of. Each group leaves
    out functions that are below cut on all its points, after multiplication with scale[batch] if that is given."""

    def __init__(self, basis, batches, deriv, dtype, cut, spare, scale=None):
        self.basis, self.batches, self.deriv, self.dtype, self.cut, self.spare, self.scale = basis, batches, deriv, dtype, cut, spare, scale
        self.lists, self.kept, self.full = [None]*len(batches), [None]*len(batches), False

    def __len__(self):
        return len(self.batches)

    def __getitem__(self, i):
        """(functions [component][point, function], their indices) for each group of batch i."""
        if self.kept[i] is not None:
            return self.kept[i]
        xyz, sizes = self.batches[i]
        x, ix = self.basis(xyz, self.deriv, self.dtype)
        if self.lists[i] is None:
            big = x.abs().amax(0)
            if self.scale is not None:
                big = big*self.scale[i][:, None].to(big.dtype)
            ix, self.lists[i] = torch.as_tensor(ix, device=x.device), []
            for b in big.split(sizes):
                keep = (b.amax(0) > self.cut).nonzero()[:, 0]
                self.lists[i].append((keep, ix[keep]))
        out = [(y[:, :, keep], at) for y, (keep, at) in zip(x.split(sizes, 1), self.lists[i])]
        if not self.full:
            self.full = free_memory(self.basis.dev) < self.spare+sum(y.nbytes for y, _ in out)
            if not self.full:
                self.kept[i] = out
        return out

    def restart(self, dtype):
        """Other numbers from now on."""
        self.dtype, self.kept, self.full = dtype, [None]*len(self), False

    def drop(self):
        self.kept, self.full = [None]*len(self), True
