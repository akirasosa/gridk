"""wB97X for closed shells in torch (Chai and Head-Gordon, 2008), with its derivatives from autograd."""
import math

import torch

OMEGA = .3
CX = (.842294, .726479, 1.04760, -5.70635, 13.2794)
CSS = (1., -4.33879, 18.2308, -31.7430, 17.2901)
COS = (1., 2.37031, -11.3995, 6.58405, -3.78132)


def _series(s2, gamma, c):
    u, out = gamma*s2/(1+gamma*s2), c[-1]
    for a in c[-2::-1]:
        out = out*u+a
    return out


def _pw92(rs, a, a1, b1, b2, b3, b4):
    r = rs.sqrt()
    return -2*a*(1+a1*rs)*torch.log1p(1/(2*a*(r*(b1+r*(b2+r*(b3+r*b4))))))


def energy(rho, sigma):
    """Energy per volume from the density and its squared gradient."""
    r = rho/2                                       # one spin
    s2 = sigma/4/r**(8/3)
    a = OMEGA/(2*(6*math.pi**2*r)**(1/3))
    short = 1-8/3*a*(math.sqrt(math.pi)*torch.erf(1/(2*a))+(2*a-4*a**3)*torch.exp(-1/(4*a*a))-3*a+4*a**3)
    wide = 1/(36*a*a)-1/(960*a**4)+1/(26880*a**6)-1/(829440*a**8)  # where the terms above cancel
    short = torch.where(a < 2, short, wide)
    ex = -1.5*(3/(4*math.pi))**(1/3)*r**(4/3)*short*_series(s2, .004, CX)
    rs, rs1 = ((3/(4*math.pi*x))**(1/3) for x in (rho, r))
    para = rho*_pw92(rs, .031091, .21370, 7.5957, 3.5876, 1.6382, .49294)
    ferro = r*_pw92(rs1, .015545, .20548, 14.1189, 6.1977, 3.3662, .62517)
    return 2*ex+2*ferro*_series(s2, .2, CSS)+(para-2*ferro)*_series(s2, .006, COS)


def wb97x(rho):
    """Energy per volume, and its derivatives by the density and by the components of its gradient."""
    use = (rho[0] > 1e-9).nonzero()[:, 0]
    r = rho[0, use].clone().requires_grad_()
    s = (rho[1:, use]**2).sum(0).requires_grad_()
    with torch.enable_grad():
        e = energy(r, s)
        vr, vs = torch.autograd.grad(e.sum(), (r, s))
    out, v = torch.zeros_like(rho[0]), torch.zeros_like(rho)
    out[use], v[0, use], v[1:, use] = e.detach(), vr, 2*vs*rho[1:, use]
    return out, v


if __name__ == '__main__':
    import numpy as np
    from pyscf.dft import numint
    g = np.random.default_rng(0)
    r = np.exp(g.uniform(-18, 6, 4000))
    d = g.normal(size=(3, 4000))*r**(4/3)*np.exp(g.uniform(-4, 2, 4000))
    x = np.vstack([r, d])
    e0, v0 = numint.NumInt().eval_xc_eff('wb97x', x, deriv=1)[:2]
    e, v = wb97x(torch.as_tensor(x))
    ok = r > 1e-7
    print('largest relative error of the energy', (abs(e.numpy()/r/e0-1))[ok].max(), 'of the potential', (abs(v.numpy()-v0)/abs(v0).max(0))[:, ok].max())
