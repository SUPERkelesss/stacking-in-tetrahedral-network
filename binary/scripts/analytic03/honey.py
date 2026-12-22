"""Rule 03. A trial tensor on a honeycomb. No graph search.

Boxes contain Python integers (midpoint +/- radius) / S.
All decisions about inequalities are exact.
"""
from collections import Counter
from fractions import Fraction as F
from itertools import combinations, product
from math import isqrt
from pathlib import Path
import numpy as np

if not __debug__:
    raise RuntimeError('run with assertions enabled')
S = 10**30
N = 10**6


def obj(x):
    return np.asarray(x, dtype=object)


class Box:
    def __init__(self, m, r=0):
        self.m = obj(m)
        self.r = np.broadcast_to(obj(r), self.m.shape)
        assert (self.r >= 0).all()

    def __getitem__(self, p):
        return Box(self.m[p], self.r[p])

    def __neg__(self):
        return Box(-self.m, self.r)

    def __add__(self, t):
        return Box(self.m+t.m, self.r+t.r)

    def __mul__(self, t):
        return bilinear(self, t, lambda a, b: a*b)

    def __matmul__(self, t):
        return bilinear(self, t, lambda a, b: a@b)

    def mag(self):
        return abs(self.m)+self.r

    def inv(self):
        lo, hi = self.bounds()
        assert lo > 0
        return value(1/hi, 1/lo)

    def bounds(self):
        m, r = self.m.item(), self.r.item()
        return F(m-r, S), F(m+r, S)


def ends(a, b):
    return Box((a+b)//2, (b-a+1)//2)


def value(lo, hi=None):
    hi = lo if hi is None else hi
    return ends(int(F(lo)*S//1), -int(-F(hi)*S//1))


def bilinear(x, y, op):
    m = op(x.m, y.m)
    r = op(x.mag(), y.r)+op(x.r, abs(y.m))
    return ends((m-r)//S, -(-(m+r)//S))


def stack(v):
    return Box(np.stack([x.m for x in v]), np.stack([x.r for x in v]))


def change(t, g, j):
    return bilinear(t, g, lambda a, b: np.moveaxis(
        np.tensordot(a, b, axes=(j, 1)), -1, j))


def kron(t, u):
    return bilinear(t, u, np.kron)


def tensors(trial):
    # The first basis index is always the most significant bit.
    c = F(-115, 1000)
    v = [0, c, F(-47, 100), 0]
    w = [1, 0, -F(158, 100000)/c**2, F(785, 1000000)/c**3]
    ix = np.indices((2,)*3).sum(0)
    E, V, W = [stack([value(a) for a in t])[ix] for t in
               ([1, 0, 0, 0], v, w)]
    if not trial:
        return kron(E, E)+kron(V, V), kron(W, W)
    lo, hi = S, 2*S
    while hi-lo > 1:
        a = (lo+hi)//2
        if a**3-3*a*S*S+S**3 > 0:
            hi = a
        else:
            lo = a
    r = ends(lo, hi)
    r2, r3 = r*r, r*r*r
    q = -(value(1)+value(4)*r3).inv()
    t = stack([value(1), value(0), q*r*(value(2)*r2+(-r)+value(-2)),
               q*(r3+value(3)*r2+value(-1)), q*r*(value(4)+(-r3))])
    A, B = t[ix], t[1+ix]
    return (kron(W, kron(A, E)+kron(B, V)),
            kron(kron(E, A)+kron(V, B), W))


def centre(P, Q):
    n = len(P.m)

    def send(A, t):
        t = A@t@t
        return t*t[0].inv()

    f = Box(obj([S]+[0]*(n-1)))
    for _ in range(50):
        g = Box(send(Q, f).m)
        f = Box(send(P, g).m)
    radius = [0]+[S//10**20]*(n-1)
    f, g = Box(f.m, radius), Box(g.m, radius)
    for A, x, y in [(P, g, f), (Q, f, g)]:
        h = send(A, x)
        assert (abs(h.m[1:]-y.m[1:])+h.r[1:] < y.r[1:]).all()
    # Brouwer now gives actual mutually consistent messages in these boxes.
    z = f@g
    B, C = [g], [f]
    for i in range(1, n):
        B.append(stack([-f[i]]+[value(int(i == j)) for j in range(1, n)]))
        C.append(stack([-g[i]]+[z*value(int(i == j))+(-(g[i]*f[j]))
                                for j in range(1, n)]))

    def normalize(A, H):
        H = stack(H)
        for j in range(3):
            A = change(A, H, j)
        c = A[0, 0, 0]
        return A*c.inv(), c

    U, u = normalize(P, B)
    V, v = normalize(Q, C)
    return U, V, u*v*(z*z*z).inv()


def gauges(trial):
    lines = Path(__file__).with_name('legs.txt').read_text('ascii').splitlines()
    assert len(lines) == 62
    rows = [[int(t) for t in l.split()] for l in lines]

    def read(start, n):
        g = [[F(x, N) for x in r] for r in rows[start:start+n]]
        u = [r+[F(i == j) for j in range(n)] for i, r in enumerate(g)]
        for i in range(n):
            w = next(j for j in range(i, n) if u[j][i])
            u[i], u[w] = u[w], u[i]
            u[i] = [x/u[i][i] for x in u[i]]
            for j in range(n):
                if i != j:
                    u[j] = [x-u[j][i]*y for x, y in zip(u[j], u[i])]
        H = [list(row) for row in zip(*(r[n:] for r in u))]
        return [stack([stack([value(x) for x in r]) for r in t])
                for t in [g, H]]

    out = {}
    for d in [0, 1]:
        for i, j in product([2, 3], repeat=2):
            p, q = read((4*d+2*(i-2)+j-2)*7, 7) if trial else read(56+3*d, 3)
            out[0, i, j, d], out[1, j, i, d] = p, q
    return out


def positive(A):
    # Fraction-free symmetric elimination. The pivots are leading minors.
    a, d = A.copy(), 1
    for _ in range(len(A)):
        v = a[0, 0]
        if v <= 0:
            return False
        a = (v*a[1:, 1:]-a[1:, :1]*a[:1, 1:])//d
        d = v
    return True


def norm(t, frob=False):
    n = t.m.shape[0]
    if frob:
        return 1+isqrt(sum(x*x for x in t.mag().flat))  # units 1/S
    A = Box(t.m.reshape(n, -1), t.r.reshape(n, -1))
    G = A@Box(A.m.T, A.r.T)
    H = G.m+np.diag(G.r.sum(axis=1))
    assert (H == H.T).all()
    # An integer upper bound on the norm in units 1/S.
    lo, hi = 0, 2**22
    step = S//10**6
    eye = np.diag(obj([1]*n))

    def ok(x):
        return positive((x*step)**2*eye-S*H)

    assert ok(hi)
    while hi-lo > 1:
        m = (lo+hi)//2
        if ok(m):
            hi = m
        else:
            lo = m
    return hi*step


def check_costs(T, trial):
    G = gauges(trial)
    caps = [1313, 1675, 2336, 6887] if trial else [1377, 1377, 1377, 7247]
    for u, A in enumerate(T):
        stats = [0]*4
        for h in [2, 3]:
            for nbr in product([2, 3], repeat=h):
                prod = 1
                for j in range(3):
                    t = A[tuple([slice(1, None)]*h+[0]*(3-h))]
                    for i, v in enumerate(nbr):
                        t = change(t, G[u, h, v, int(i == j)], i)
                    if h == 3 and j:
                        t = Box(np.moveaxis(t.m, j, 0), np.moveaxis(t.r, j, 0))
                    prod *= norm(t, frob=(h == 2 and j == 2))
                l = sum(nbr)-4 if h == 2 else 3
                stats[l] = max(stats[l], prod)
                assert prod < (caps[l]*(S//10000))**3
        print('local factors x 1000 (for display)', u,
              [round((v/S**3)**(1/3)*1000, 5) for v in stats])
    a,b,r = scalar(trial)
    assert all(F(caps[k],10000)**3 < (a*F(999,1000))**3*r**(2-k)
               for k in range(3))
    assert F(caps[3],10000) < b*F(999,1000)


def scalar(trial):
    return ((F('.234'),F('.690'),F('.425')) if trial
            else (F('.138'),F('.726'),F(1)))


def shapes():
    """An explicit list of translates. Exhaustiveness is not needed."""
    base = [(0, 0, 0), (-1, 0, 1), (-1, 0, 0),
            (-1, -1, 1), (0, -1, 0), (0, -1, 1)]

    def edge(a, b):
        return (a, b) if a[2] == 0 else (b, a)

    def face(p):
        v = [(x+p[0], y+p[1], t) for x, y, t in base]
        return set(edge(x, y) for x, y in zip(v, v[1:]+v[:1]))

    D = [(0, 0), (1, 0), (0, 1)]

    def nb(p):
        a, b, u = p
        return [(a+(2*u-1)*x, b+(2*u-1)*y, 1-u) for x, y in D]

    def adj(p):
        x, y = p
        return [(x+i-k, y+j-l) for i, j in D for k, l in D if (i, j) != (k, l)]

    def outer(p, q):
        x, y, _ = p
        f, = [g for g in (face((x+i, y+j)) for i, j in product(range(2), repeat=2))
              if {edge(p, r) for r in nb(p) if r != q} <= g]
        return f

    def canon(E):
        x, y, _ = min(a for a, b in E)
        return tuple(sorted((i-x, j-y, u-x, v-y)
                            for (i, j, _), (u, v, _) in E))

    shapes = {}

    def keep(E):
        assert all(b in nb(a) for a, b in E)
        shapes[canon(E)] = sorted(E)

    h = (0, 0)
    def growing(U, m=3):
        if m:
            for w in {z for p in U for z in adj(p)} - U:
                growing(U|{w},m-1)
        faces = list(map(face, U))
        T = set.union(*faces)
        keep(T)
        if len(faces) == 4:
            return
        for A, B in combinations(faces, 2):
            if A&B:
                keep(T-(A&B))
    growing({h})
    for t in range(2):
        p = (0, 0, t)
        for q in nb(p):
            keep(outer(p, q) | outer(q, p) | {edge(p, q)})
        for q, r in combinations(nb(p), 2):
            keep(outer(q, p) | outer(r, p) | {edge(p, q), edge(p, r)})
    return list(shapes.values())


def sizes(E):
    degree = Counter(x for edge in E for x in edge)
    assert set(degree.values()) <= {2, 3}
    seen = {E[0][0]}
    for _ in degree:
        for a, b in E:
            if a in seen or b in seen:
                seen |= {a, b}
    assert seen == set(degree)
    return len(seen), sum(k == 3 for k in degree.values())


def contract(E, T):
    slots = {}
    for i, edge in enumerate(E):
        for x in edge:
            slots.setdefault(x, []).append(i)
    nodes = [(v, T[p[2]][tuple([slice(1, None)]*len(v)+[0]*(3-len(v)))])
             for p, v in slots.items()]
    while len(nodes) > 1:
        candidates = []
        for i, j in combinations(range(len(nodes)), 2):
            a, b = nodes[i][0], nodes[j][0]
            overlap = len(set(a) & set(b))
            if overlap:
                candidates.append((len(a)+len(b)-2*overlap, i, j))
        _, i, j = min(candidates)
        b, B = nodes.pop(j)
        a, A = nodes.pop(i)
        s = sorted(set(a) & set(b))
        indices = ([a.index(k) for k in s], [b.index(k) for k in s])
        c = [k for k in a+b if k not in s]
        t = bilinear(A, B, lambda x, y: np.tensordot(x, y, axes=indices))
        nodes.append((c, t))
    return nodes[0][1].bounds()


# Two horizontal directions carry the discount on 2--2 edges.
# The third (vertical) direction need not record the degree at the far end.
def prices(a, b, r, trial):
    # A slot is -1 if still joined, 0 for inactive, 2 or 3 for the
    # degree already seen. Vertically use 3 for either active degree.
    D = (-1, 0, 2, 3)
    slots = (D, D, (-1, 0, 3))
    words = list(product(*slots))

    def canonical(w):
        i, j, z = w
        return max(i, j), min(i, j), z

    def size(w):
        return 3-w.count(-1)

    marked = sorted({canonical(w) for w in words if max(w)>0 and size(w)<3},
                    key=lambda w: (size(w), w))
    vals = (8215, 7175, 8357, 2274, 966, 7117, 1345,
            6921, 2274, 8125, 3007, 6995, 8029)
    assert len(marked) == len(vals)
    tbl = dict(zip(marked, vals))

    def cost(w):
        k = sum(j>0 for j in w)
        return (0, 0, a*r**w.count(2), b)[k]

    def G(w):
        if max(w) <= 0:
            return F(1)
        if size(w) == 3:
            return cost(w)
        if trial:
            return F(tbl[canonical(w)], 10000)
        return F(800 if size(w)==1 else 225 if 0 in w else 776, 1000)

    def put(w, i, x):
        return w[:i]+(x,)+w[i+1:]

    # At an unmarked neighbour, forget any inactive severed slots.
    for u in words:
        if max(u)<=0:
            for i in range(3):
                if u[i]==-1:
                    for v in slots[i][1:]:
                        assert G(put(u,i,v)) <= G(put((-1,)*3,i,v))
    count, peak = 0, F()
    for w in marked:
        J = [i for i,t in enumerate(w) if t == -1]
        choices = [[u for u in words if u[i]==-1 and
                    (max(u)==-1 or max(u)>0 and size(u)<=size(w))] for i in J]
        for ns in product(*choices):
            v = F()
            for bits in product((0,1),repeat=len(J)):
                t = w
                for i,e in zip(J,bits):
                    t = put(t, i, 3*e)
                k = sum(h>0 for h in t)
                c = cost(t)
                if not c:
                    continue
                for i,u,e in zip(J,ns,bits):
                    c *= G(put(u, i, e*(k if i<2 else 3)))/G(u)
                v += c
            peak = max(peak,v/G(w))
            count += 1
    print('continuations, peak ratio', count, float(peak))
    assert count == 166 and peak < F(999,1000)
    return (G((-1,-1,3)), G((2,-1,-1)), G((3,-1,-1)))


def matrices(a,b,r):
    # Horizontal half-edges are labelled 0,2,3. The vertical edge is binary.
    T = obj([[[F(0)]*2 for _ in range(3)] for _ in range(3)])
    for i,j,h in product(range(3),range(3),range(2)):
        k = (i>0)+(j>0)+h
        if (i==0 or i+1==k) and (j==0 or j+1==k):
            T[i,j,h] = (F(1), F(), a, b)[k]
    J = obj([[1,0,0],[0,r,1],[0,1,1]])
    return T,J


def scalar_anchor(a,b,r,trial):
    x,y,z = prices(a,b,r,trial)
    # On a 7 by 7 patch, propagate the vertical string row by row.
    # The root is P in the central cell. Every exterior neighbour
    # has one exposed slot. Use G there whenever that slot is active.
    T,J = matrices(a,b,r)
    left = obj([1,y,z])
    H = [T,T.copy()]
    H[1][0,0,0] = 0
    T = T.reshape(3,6)
    gates = {}
    for root,first in product(range(2),repeat=2):
        A = left[None,:] if first else J
        M = A@H[root].transpose(0,2,1).reshape(3,6)
        gates[root,first] = (M.reshape(-1,3)@J@T).reshape(-1,3,2)
    u = obj([F(1)])
    for _ in range(7):
        u = np.kron(u,obj([1,x]))
    v = u
    for i in range(7):
        for j in range(7):
            K = gates[i==3 and j==3, j==0]
            v = (K.reshape(len(K),6).T @ v.reshape(len(K),-1)).reshape(3,2,-1)
            v = v.transpose(0,2,1)
        v = left@v.reshape(3,-1)
    val = v@u
    print('scalar anchored sum bound', float(val))
    assert val < (F('.000088') if trial else F('.000034'))


def scalar_strip(a,b,r,trial):
    # Exact integer iterates with one common scale.
    T,J = matrices(a,b,r)
    H = (J@T.reshape(3,6)).reshape(3,3,2)
    scale = 1000000
    assert all((v*scale).denominator==1 for v in H.flat)
    H = np.vectorize(lambda x:int(x*scale),otypes=[object])(H)
    R = np.tensordot(H,H,axes=(2,2)).transpose(0,2,1,3).reshape(9,9)
    n = 8
    def step(u):
        v = u.reshape(3,-1).T.reshape(-1)
        for _ in range(n//2):
            v = (R@v.reshape(9,-1)).T.reshape(-1)
        return v

    # Divide by the common scale after each step to keep the vector short.
    # The iterates only suggest a positive vector for the final inequality.
    u = obj([10**30]*(3**n))
    for _ in range(32):
        u = 1+step(u)//scale**n
    assert (u>0).all() and np.array_equal(u.reshape(9,-1).T.reshape(-1),u)
    v = step(u)
    z = max(F(y,x*scale**n) for y,x in zip(v,u))
    p = (z-1)*N/n
    print('scalar strip upper bound x 1e6', float(p))
    cap = F('2.93813') if trial else F('3.57442')
    assert p < cap
    return cap


def evaluate(trial):
    a,b,r = scalar(trial)
    U, V, z = centre(*tensors(trial))
    check_costs((U, V), trial)
    l, h = z.bounds()
    assert 1 < l <= h
    # All pressures below are multiplied by one million.
    baseline = ((l-1-(l-1)**2/2) if trial else (h-1))*N/2
    scalar_anchor(a,b,r,trial)
    p = scalar_strip(a,b,r,trial)
    W, H, delta, total = F(), F(), F('0.0001'), F()
    assert F('.9995')*(1+F('.00009')) < 1-delta
    table = {}
    for E in shapes():
        n, k = sizes(E)
        degree = Counter(p for edge in E for p in edge)
        count = sum(degree[u]==degree[v]==2 and u[1]==v[1] for u,v in E)
        w = a**(n-k)*b**k*r**count
        W += w/2
        H += n*w/2
        l, h = contract(E, (U, V))
        q = [v*N/(2*(1+t)**n) for v in (l, h) for t in (-delta, delta)]
        val = min(q) if trial else max(q)
        total += val
        m, t = table.get((n, k), (0, F()))
        table[n, k] = (m+1, t+val)
    # Last two columns in units of 10^-12 per vertex.
    claims = [
        (6, 0, 1, 950251, -13345),
        (10, 0, 3, 385, 1),
        (10, 2, 3, 18007, 64),
        (12, 2, 3, 194, 0),
        (13, 2, 12, -112, 0),
        (13, 4, 2, -447, 1),
        (14, 2, 18, 14, 0),
        (14, 4, 9, 254, 0),
        (16, 6, 3, 34, 1),
        (17, 6, 12, -15, 0),
        (18, 6, 29, 4, 1),
    ]
    assert len(table) == len(claims) and sum(v[0] for v in table.values()) == 95
    for n, k, count, lower, upper in claims:
        c, t = table[n, k]
        assert count == c and (t*N >= lower if trial else t*N <= upper)
        print(n, k, count, round(float(t), 10))
    tail = p-N*W+N*H**2/2
    print('baseline, small, W, H, tail', *map(float, (baseline, total, W*N, H*N, tail)))
    assert tail > 0
    if trial:
        assert baseline > F('8.368060') and tail < F('.00567')
        assert W*N > F('2.93264') and H*N < F('18.77')
    else:
        assert baseline < F('4.113994') and tail < F('.00112')
        assert W*N > F('3.57355') and H*N < F('21.97')
    return baseline+total+(-tail if trial else tail)


if __name__ == '__main__':
    num, den = evaluate(True), evaluate(False)
    print('trial, norm, difference x 1e6', *map(float, (num, den, num-den)))
    assert num-den > F('5.229')
    print('PASS 03 honeycomb lower bound')
