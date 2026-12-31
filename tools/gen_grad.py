"""Generate src/kernels_grad.inc: forces of the seminumerical exchange energy, and G = A F, in one pass.

For E = m sum_g w(g) sum_ab Fa(a,g) A_ab(g) Fb(b,g) with fixed Fa and Fb, a kernel adds
    Ga, Gb   as the kernels of tools/gen.py,
    gR(x,g)  m sum_ab Fa Fb (d/dA + d/dB) A_ab = minus the derivative for moving the grid point,
    fA, fB   the derivatives for moving the two centres, summed over the grid with the weights.
Moving a centre raises or lowers the degree by one, so [e|0], |e| = la-1..la+lb+1, is enough. The product
density D_e = sum Fa(a) S(q), a+q = e, turns each force component into one sum over e:
    d/dA+d/dB: sum_e D_e (sum_k 2p [e+x] + 2b AB_x [e] - e_x [e-x]),
    d/dB:      sum_e D_e (sum_k 2b ([e+x] + AB_x [e])) - sum_b b_x Fb(b) [Fa|b-x].
"""
import sys
from math import comb
from multiprocessing import Pool
from gen import CLS, comps, dec, name, nm, recurrence, search
def add(a, b): return tuple(x+y for x, y in zip(a, b))
UNIT = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
ARGS = "const double*R,const double*W,int K,const prim*p,const double*b2,const double*AB,double m,const double*Fa,const double*Fb,double*Ga,double*Gb,double*gR,double*fA,double*fB"

def orders(la, lb, sc):
    top = la+lb; low = top if sc else la
    return [l for l in ((top-1, top, top+1) if sc else range(low-1, top+2)) if l >= 0]

def contract(la, lb, one, sc):
    """Constants and the statements after the integrals. A: [e|0]; P, Q: the same times 2p and 2b, summed over primitives."""
    ca, cb = comps(la), comps(lb); bet = [q for l in range(lb, (lb if sc else 0)-1, -1) for q in comps(l)]; mon, o = {}, ""
    A = (lambda e: nm(e, 0)) if one else (lambda e: "A%d%d%d" % e)
    P, Q = lambda e: "P%d%d%d" % e, lambda e: "Q%d%d%d" % e
    def shift(q, b):  # (r-B)^b = sum_q comb(b,q) AB^(b-q) (r-A)^q
        t = tuple(b[i]-q[i] for i in range(3))
        return None if min(t) < 0 or sc and any(t) else (comb(b[0], q[0])*comb(b[1], q[1])*comb(b[2], q[2]), t)
    def times(c, x):
        n, t = c
        if not any(t): return x
        k = "M%d%d%d_%d" % (*t, n)
        mon.setdefault(k, f"  const vd {k}=SET1({float(n)}"+"".join("*AB[%d]" % i for i in range(3) for _ in range(t[i]))+");\n")
        return f"{k}*{x}"
    def total(f, src): return "+".join(times(shift(q, b), x) for q, b, x in f(src) if shift(q, b))
    for i in range(len(ca)): o += f"   const vd a{i}=LD(Fa+{i}*BLK+g);\n"
    for j in range(len(cb)): o += f"   const vd b{j}=LD(Fb+{j}*BLK+g);\n"
    for n, q in enumerate(bet): o += f"   const vd S{n}="+total(lambda s: [(q, b, f"b{j}") for j, b in enumerate(cb)], 0)+";\n"
    for i, a in enumerate(ca): o += f"   ST(Ga+{i}*BLK+g,LD(Ga+{i}*BLK+g)+"+"+".join(f"{A(add(a, q))}*S{n}" for n, q in enumerate(bet))+");\n"
    for n, q in enumerate(bet): o += f"   const vd y{n}="+"+".join(f"{A(add(a, q))}*a{i}" for i, a in enumerate(ca))+";\n"
    for j, b in enumerate(cb): o += f"   ST(Gb+{j}*BLK+g,LD(Gb+{j}*BLK+g)+"+total(lambda s: [(q, b, f"y{n}") for n, q in enumerate(bet)], 0)+");\n"
    D = {}
    for i, a in enumerate(ca):
        for n, q in enumerate(bet): D.setdefault(add(a, q), []).append(f"a{i}*S{n}")
    d = lambda e: "D%d%d%d" % e
    for e, t in D.items(): o += f"   const vd {d(e)}="+"+".join(t)+";\n"
    if not sc:
        o += "   const vd s="+("tb*("+"+".join(f"y{n}*S{n}" for n in range(len(bet)))+")" if one else "+".join(f"{Q(e)}*{d(e)}" for e in D))+";\n"
        low = comps(lb-1) if lb else []
        for j, b in enumerate(low): o += f"   const vd L{j}="+total(lambda s: [(q, b, f"y{n}") for n, q in enumerate(bet)], 0)+";\n"
    for x in range(3):
        raised = lambda f: "+".join(f"{f(add(e, UNIT[x]))}*{d(e)}" for e in D)
        lowered = "+".join(("" if e[x] == 1 else f"SET1({e[x]}.)*")+f"{A(dec(e, x))}*{d(e)}" for e in D if e[x])
        o += f"   const vd t{x}={raised(A if one else P)};\n   const vd f{x}=mm*("+("tp*" if one else "")+f"t{x}"+("" if sc else f"+SET1(AB[{x}])*s")+(f"-({lowered})" if lowered else "")+");\n"
        o += f"   ST(gR+{x}*BLK+g,LD(gR+{x}*BLK+g)+f{x});sP{x}+=w*f{x};\n"
        if not sc:
            lowered = "+".join(("" if b[x] == 1 else f"SET1({b[x]}.)*")+f"b{j}*L{low.index(dec(b, x))}" for j, b in enumerate(cb) if b[x])
            o += f"   sB{x}+=w*mm*("+(f"tb*t{x}" if one else raised(Q))+f"+SET1(AB[{x}])*s"+(f"-({lowered})" if lowered else "")+");\n"
    return "".join(mon.values()), o

def kernel(la, lb, axis, one=False, sc=False):
    od, top = orders(la, lb, sc), la+lb+1; nodes, _ = recurrence(od, axis, sc); mon, body = contract(la, lb, one, sc)
    h = f"static void KN(g{name(la, lb, one, sc)})({ARGS}){{\n{mon}  vd "+",".join(f"s{c}{x}=ZERO" for c in ("P" if sc else "PB") for x in range(3))+";const vd mm=SET1(m);\n"
    h += "  for(int g=0;g<BLK;g+=VL){const vd RX=LD(R+g),RY=LD(R+BLK+g),RZ=LD(R+2*BLK+g),w=LD(W+g);\n"
    acc = [("A", "", e) for l in od if l < top for e in comps(l)]+[("P", "tp*", e) for e in comps(top)]
    if not sc: acc = [a for a in acc if a[0] == "A"]+[("P", "tp*", e) for l in range(la+1, top+1) for e in comps(l)]+[("Q", "tb*", e) for l in range(la, top+1) for e in comps(l)]
    n = lambda c, e: c+"%d%d%d" % e
    if one: h += "   const prim*q=p;const int k=0;\n"
    else: h += "   vd "+",".join(f"{n(c, e)}=ZERO" for c, _, e in acc)+";\n   for(int k=0;k<K;k++){const prim*q=p+k;\n"
    h += "   const vd tp=SET1(2*q->p),tb=SET1(b2[k]);(void)tb;\n"
    h += "   const vd X=SET1(q->P[0])-RX,Y=SET1(q->P[1])-RY,Z=SET1(q->P[2])-RZ,h=SET1(q->h);(void)h;\n"
    if not sc: h += "   const vd PAx=SET1(q->PA[0]),PAy=SET1(q->PA[1]),PAz=SET1(q->PA[2]);\n"
    h += f"   vd B[{top+1}];BOYS({top},X*X+Y*Y+Z*Z,q,B);\n"+"".join(f"   const vd B{m}=B[{m}];\n" for m in range(top+1))
    h += "".join(f"   const vd {a}={b};\n" for a, b, _ in nodes)
    if not one: h += "".join(f"   {n(c, e)}+={f}{nm(e, 0)};\n" for c, f, e in acc)+"   }\n"
    h += body+"  }\n"
    for x in range(3): h += f"  {{const double a=HSUM(sP{x})"+("" if sc else f",b=HSUM(sB{x})")+f";fA[{x}]+=a"+("" if sc else f"-b;fB[{x}]+=b")+";}\n"
    return h+"}\n"

def work(c):
    o = ""
    for sc in (False, True):
        ax = search(orders(*c, sc), sc)
        for one in (False, True): o += kernel(*c, ax, one, sc)
    return o
if __name__ == '__main__':
    with Pool() as p: R = p.map(work, CLS[::-1], 1)[::-1]
    t = f"static const gfun KN(gtable)[{len(CLS)}][2][2]={{\n"+",\n".join("{{KN(g%s),KN(g%s)},{KN(g%s),KN(g%s)}}" % tuple(name(*c, one, sc) for one in (0, 1) for sc in (0, 1)) for c in CLS)+"};\n"
    open(sys.argv[1], 'w').write("/* generated by tools/gen_grad.py */\n"+"".join(R)+t)
