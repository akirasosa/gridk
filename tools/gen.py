"""Generate src/kernels.inc: A_ab(g) contracted with the density on the fly.

For a shell pair and grid points g the kernel adds
    Ga(a,g) += sum_b A_ab(g) Fb(b,g),   Gb(b,g) += sum_a A_ab(g) Fa(a,g),
    A_ab(g) = sum_k <a_k | 1/|r-g| | b_k>.
[e|0]^(0) comes from the Obara-Saika vertical recurrence. The horizontal step is moved
onto the density, so no integral is stored. Which axis each recurrence step lowers is
chosen by a random local search over operation count and register pressure.
"""
import random, sys
from math import comb
from multiprocessing import Pool
LMAX = 4
CLS = [(a, b) for a in range(LMAX+1) for b in range(a+1)]
def comps(l): return [(x, y, l-x-y) for x in range(l, -1, -1) for y in range(l-x, -1, -1)]
def dec(a, i): b = list(a); b[i] -= 1; return tuple(b)
def nm(a, m): return f"B{m}" if sum(a) == 0 else "I%d%d%d_%d" % (*a, m)
PA = ['PAx', 'PAy', 'PAz']; PC = ['X', 'Y', 'Z']

def recurrence(orders, axis, sc):
    """Nodes (name, expression, dependencies) in demand order, and the operation count.
    orders: the degrees |e| wanted. axis[e] is the direction lowered for e. sc: both shells share a centre, so PA = 0."""
    nodes, done, ops = [], {}, 0
    def diff(a, m):
        nonlocal ops
        k = ('D', a, m)
        if k not in done:
            x, y = I(a, m), I(a, m+1); done[k] = n = "D%d%d%d_%d" % (*a, m)
            nodes.append((n, f"h*({x}-{y})", (x, y))); ops += 2
        return done[k]
    def I(a, m):
        nonlocal ops
        if sum(a) == 0: return nm(a, m)
        k = (a, m)
        if k in done: return done[k]
        i = axis[a]; a1 = dec(a, i)
        if sc: dep = [I(a1, m+1)]; e = f"-{PC[i]}*{dep[0]}"; ops += 1
        else: dep = [I(a1, m), I(a1, m+1)]; e = f"{PA[i]}*{dep[0]}-{PC[i]}*{dep[1]}"; ops += 2
        if a1[i]:
            d = diff(dec(a1, i), m); dep.append(d); ops += not sc
            e += f"+{'' if a1[i] == 1 else 'SET1(%r)*' % float(a1[i])}{d}"
        done[k] = n = nm(a, m); nodes.append((n, e, tuple(dep))); return n
    for l in orders:
        for e in comps(l): I(e, 0)
    return nodes, ops

def live(nodes, orders):
    """Largest number of values alive at once."""
    last = {x: i for i, (_, _, d) in enumerate(nodes) for x in d}
    for l in orders:
        for e in comps(l): last[nm(e, 0)] = len(nodes)
    ends = [0]*(len(nodes)+1); cur = peak = 0
    for n, _, _ in nodes: ends[last[n]] += 1
    for i in range(len(nodes)): cur += 1; peak = max(peak, cur); cur -= ends[i]
    return peak

def degrees(la, lb, sc): return range(la+lb if sc else la, la+lb+1)

def search(orders, sc=False, seed=0, iters=1500, lam=.15):
    rng = random.Random(seed); es = [e for l in range(1, max(orders)+1) for e in comps(l)]
    opt = {e: [i for i in range(3) if e[i]] for e in es}; free = [e for e in es if len(opt[e]) > 1]; best = None
    def score(ax): n, o = recurrence(orders, ax, sc); return o+lam*live(n, orders)
    for _ in range(4):
        ax = {e: rng.choice(opt[e]) for e in es}; s = score(ax)
        for _ in range(iters//4 if free else 0):
            c = dict(ax)
            for e in rng.sample(free, min(len(free), rng.choice([1, 1, 2, 3]))): c[e] = rng.choice(opt[e])
            t = score(c)
            if t <= s: ax, s = c, t
        if best is None or s < best[1]: best = ax, s
    return best[0]

def name(la, lb, one, sc): return f"k{la}{lb}{'m' if one else 'n'}{'c' if sc else ''}"

def kernel(la, lb, axis, one=False, sc=False):
    """C text. one: a single primitive pair, so nothing is accumulated."""
    nodes, _ = recurrence(degrees(la, lb, sc), axis, sc); L = la+lb; ca, cb = comps(la), comps(lb)
    bet = [q for l in range(lb, (lb if sc else 0)-1, -1) for q in comps(l)]
    T, mon = {}, {}
    for q in bet:
        for j, b in enumerate(cb):
            if all(b[i] >= q[i] for i in range(3)):
                c = 1
                for i in range(3): c *= comb(b[i], q[i])
                T[q, j] = c, tuple(b[i]-q[i] for i in range(3))
    def M(c, t):
        k = "M%d%d%d_%d" % (*t, c)
        mon.setdefault(k, f"  const vd {k}=SET1({float(c)}"+"".join("*AB[%d]" % i for i in range(3) for _ in range(t[i]))+");\n"); return k
    A = lambda a, q: "A%d%d%d" % tuple(a[k]+q[k] for k in range(3))
    tg = [e for l in range(L if sc else la, L+1) for e in comps(l)]; an = lambda e: "A%d%d%d" % e
    s = ""
    for qi, q in enumerate(bet):
        t = [(T[q, j], j) for j in range(len(cb)) if (q, j) in T]
        s += f"   const vd S{qi}="+(f"LD(Fb+{t[0][1]}*BLK+g)" if sum(q) == lb else "+".join(f"{M(*c)}*LD(Fb+{j}*BLK+g)" for c, j in t))+";\n"
    for i, a in enumerate(ca):
        s += f"   ST(Ga+{i}*BLK+g,LD(Ga+{i}*BLK+g)+"+"+".join(f"{A(a, q)}*S{qi}" for qi, q in enumerate(bet))+");\n"
    for qi, q in enumerate(bet):
        s += f"   const vd y{qi}="+"+".join(f"{A(a, q)}*LD(Fa+{i}*BLK+g)" for i, a in enumerate(ca))+";\n"
    for j in range(len(cb)):
        t = [(T[q, j], qi) for qi, q in enumerate(bet) if (q, j) in T]
        s += f"   ST(Gb+{j}*BLK+g,LD(Gb+{j}*BLK+g)+"+"+".join(f"y{qi}" if sum(c[1]) == 0 else f"{M(*c)}*y{qi}" for c, qi in t)+");\n"
    h = f"static void KN({name(la, lb, one, sc)})(const double*R,int K,const prim*p,const double*AB,const double*Fa,const double*Fb,double*Ga,double*Gb){{\n"+"".join(mon.values())
    h += "  for(int g=0;g<BLK;g+=VL){const vd RX=LD(R+g),RY=LD(R+BLK+g),RZ=LD(R+2*BLK+g);\n"
    if one: h += "   const prim*q=p;\n"
    else: h += "   vd "+",".join(f"{an(e)}=ZERO" for e in tg)+";\n   for(int k=0;k<K;k++){const prim*q=p+k;\n"
    h += "   const vd X=SET1(q->P[0])-RX,Y=SET1(q->P[1])-RY,Z=SET1(q->P[2])-RZ,h=SET1(q->h);(void)h;\n"
    if L and not sc: h += "   const vd PAx=SET1(q->PA[0]),PAy=SET1(q->PA[1]),PAz=SET1(q->PA[2]);\n"
    h += f"   vd B[{L+1}];BOYS({L},X*X+Y*Y+Z*Z,q,B);\n"+"".join(f"   const vd B{m}=B[{m}];\n" for m in range(L+1))
    for n, e, _ in nodes: h += f"   const vd {n}={e};\n"
    for e in tg: h += f"   {'const vd ' if one else ''}{an(e)}{'' if one else '+'}={nm(e, 0)};\n"
    return h+("" if one else "   }\n")+s+"  }\n}\n"

def work(c):
    o = ""
    for sc in (False, True):
        ax = search(degrees(*c, sc), sc)
        for one in (False, True): o += kernel(*c, ax, one, sc)
    return o
if __name__ == '__main__':
    with Pool() as p: R = p.map(work, CLS[::-1], 1)[::-1]
    t = f"static const kfun KN(table)[{len(CLS)}][2][2]={{\n"+",\n".join("{{KN(%s),KN(%s)},{KN(%s),KN(%s)}}" % tuple(name(*c, one, sc) for one in (0, 1) for sc in (0, 1)) for c in CLS)+"};\n"
    open(sys.argv[1], 'w').write("/* generated by tools/gen.py */\n"+"".join(R)+t)
