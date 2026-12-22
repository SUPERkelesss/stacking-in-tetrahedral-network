"""Integer norm checks and small tensor contractions for support 03.

All floating point linear algebra only proposes integer matrices.
Run without -O so that all assertions are checked.
"""
from pathlib import Path
from fractions import Fraction as F
from functools import lru_cache
from math import isqrt, prod
from itertools import product, permutations
import os
import sys
import ctypes as ct
import shutil

import numpy as np

from mk import DATA, price, pairs, powers, word, GAMMA, canonical, CORNER

Q = 1 << 44
N = 64
D = (-1, -1024, 1, 1024)
Z = np.int64
I = np.eye(N, dtype=Z)
NN = 1 << 24
SIGNS = (1,1,-1,1,-1,-1)
C = [sum(((w>>j)&1)*s for j,s in enumerate(SIGNS)) % 3 for w in range(N)]
lib = None


def init(path, threads):
    global lib, runtime
    if os.name == 'nt' and shutil.which('g++'):
        # The MinGW OpenMP runtime may live beside the compiler.
        runtime = os.add_dll_directory(str(Path(shutil.which('g++')).resolve().parent))
    lib = ct.CDLL(str(Path(path).resolve()))
    vp, i, z = ct.c_void_p, ct.c_int, ct.c_int64
    lib.qmul.argtypes = (i, i, i, vp, vp, vp)
    lib.qsquare.argtypes = (i, vp, vp)
    lib.qratio.argtypes = (i, vp, z, z, vp)
    for fn in (lib.qmul, lib.qsquare, lib.qratio, lib.qthreads):
        fn.restype = None
    lib.qthreads(threads)


def divup(x, y=Q):
    return -(-x // y)


def sqrtup(n):
    return isqrt(n-1)+1 if n else 0


def sq(a):
    if a is None:
        return 0
    v = (ct.c_uint64 * 2)()
    u = np.ascontiguousarray(a)
    assert u.dtype == Z and 1 <= u.size <= NN
    lib.qsquare(u.size, u.ctypes.data, v)
    return v[0]+(v[1] << 64)


def raw(a, b):
    m, k = a.shape
    h, n = b.shape
    assert k == h and max(m*k, k*n, m*n) <= NN
    assert a.dtype == b.dtype == Z
    x, y = np.ascontiguousarray(a), np.ascontiguousarray(b.T)
    c = np.empty((m, n), dtype=Z)
    # Bounds are also required for intermediate inputs, including Gram factors.
    assert -4*Q < x.min() and x.max() < 4*Q and -4*Q < y.min() and y.max() < 4*Q
    lib.qmul(m, k, n, x.ctypes.data, y.ctypes.data, c.ctypes.data)
    return c


def ratio(a, x, y):
    if a is None:
        return None
    u = np.ascontiguousarray(a)
    assert u.dtype == Z and u.size <= NN
    w = np.empty_like(u)
    lib.qratio(u.size, u.ctypes.data, x, y, w.ctypes.data)
    return w.reshape(a.shape)


class Ball:
    """Midpoint (r+i*j)/Q, Frobenius error at most e/Q."""
    __slots__ = ('r', 'i', 'e')

    def __init__(self, r, i=None, e=0):
        assert r.dtype == Z and (i is None or i.dtype == Z and i.shape == r.shape)
        assert int(e) == e and e >= 0
        self.r, self.i, self.e = r, i, int(e)

    def norm(self):
        return sqrtup(sq(self.r)+sq(self.i))+self.e

    def scaled(self, a, b):
        return Ball(ratio(self.r, a, b), ratio(self.i, a, b),
                    divup(self.e*a, b) + sqrtup(self.r.size*(1+(self.i is not None))))

    def reshape(self, *shape):
        return Ball(self.r.reshape(*shape), None if self.i is None else self.i.reshape(*shape), self.e)

    def perm(self, p):
        return Ball(self.r.transpose(p), None if self.i is None else self.i.transpose(p), self.e)

    def conj(self):
        return Ball(self.r, None if self.i is None else -self.i, self.e)

    def float(self):
        return self.r/Q if self.i is None else self.r/Q + 1j*(self.i/Q)


def mul(a, b, ua=None, ub=None):
    # ua and ub, if supplied, bound the exact operator norms, in units of 1/Q.
    r = raw(a.r, b.r)
    i = None
    if a.i is not None and b.i is not None:
        r -= raw(a.i, b.i)
        i = raw(a.r, b.i) + raw(a.i, b.r)
    elif a.i is not None:
        i = raw(a.i, b.r)
    elif b.i is not None:
        i = raw(a.r, b.i)
    ua = a.norm() if ua is None else ua
    ub = b.norm() if ub is None else ub
    err = divup(a.e*ub + b.e*ua + a.e*b.e) + sqrtup(r.size*(1 if i is None else 2))
    return Ball(r, i, err)


def candidate(m):
    # Neither this nor the numerical solver which found the metric is trusted.
    r = np.rint(m.real*Q).astype(Z)
    i = np.rint(m.imag*Q).astype(Z) if np.iscomplexobj(m) else None
    return Ball(r, i)


def op(a, bound, label=''):
    """Prove the spectral norm <= bound/Q."""
    if min(a.r.shape) == 1:
        assert a.norm() <= bound, (label, a.norm()/Q, bound/Q)
        return
    A = Ball(a.r, a.i)
    if A.r.shape[0] > A.r.shape[1]:
        A = A.perm((1, 0))
    n = A.r.shape[0]
    G = mul(A, A.perm((1, 0)).conj(), 0, 0)
    assert G.e <= 2*n and a.e < bound
    d = (bound-a.e)**2//Q
    pad = 32*n
    h = np.eye(n, dtype=Z)*(d-pad)-G.r
    B = Ball(h, None if G.i is None else -G.i)
    try:
        L = candidate(np.linalg.cholesky(B.float()))
    except np.linalg.LinAlgError as err:
        print('failed', label, a.e/Q, bound/Q, np.linalg.eigvalsh(G.float())[-1]**.5, flush=True)
        raise err
    Y = mul(L, L.perm((1, 0)).conj(), 0, 0)
    res = sqrtup(sq(B.r-Y.r)+(sq(B.i-Y.i) if B.i is not None else 0))
    assert res + G.e + Y.e <= pad, (label, res, pad)


def gate():
    # Physical tensor, before division by its contraction with the messages.
    trans = {}
    for sign, s in product((0, 1), repeat=2):
        trans[sign, s] = []
        for t in product((0, 1), repeat=4):
            l, o, z, i = t
            if sign:
                l, i, z, o = z, o, l, i
            a = (-s-l-i) % 3
            v = (-a-z-o) % 3
            if a < 2 and v < 2:
                trans[sign, s].append((t, v))
    def visit(j, v, s, a):
        if j == 6:
            if s == v:
                yield a
            return
        for t, w in trans[int(SIGNS[j]<0), s]:
            yield from visit(j+1, v, w, tuple(x+(y << j) for x, y in zip(a, t)))
    for v in range(2):
        yield from visit(0, v, v, (0, 0, 0, 0))


def metric():
    lines = (DATA/'gauge.txt').read_text(encoding='ascii').splitlines()
    w = list(map(int, lines[0].split()))
    c = list(map(int, lines[1].split()))
    assert len(w) == len(c) == N and min(w+c) > 0
    m = np.array([[Q*int(x)//10**12 for x in line.split()] for line in lines[2:]], dtype=Z)
    assert m.shape == (N, N) and (m == m.T).all()
    labels = np.array(C)
    mix = labels[:, None] != labels
    assert not m[mix].any()
    X = Ball(m)
    op(X, 3*Q//2, 'X')
    y = candidate(np.linalg.inv(X.float())).r
    y[mix] = 0
    y = (y+y.T)//2
    Y = Ball(y)
    op(Y, 149*Q//100, 'Y0')
    err = sqrtup(sq(Q*I-raw(m, y)))+N
    assert err < Q//10000
    Y.e = divup(3*err*Q, 2*(Q-err))
    assert Y.norm() < 16*Q and Y.e < Q//1000
    return w, c, X, Y


def residual(w, cw):
    d = sum(w[l]*cw[l] for l in range(N))
    one = [[0]*N for j in range(4)]
    m = np.zeros((N,)*4, dtype=Z)
    z = 0
    for t in gate():
        l, o, r, i = t
        assert (C[l]-C[o]-C[r]+C[i]) % 3 == 0
        m[t] += 1
        b = w[l]*cw[o]*cw[r]*w[i]
        z += b
        for j, x in enumerate(t):
            one[j][x] += b//(w if j in (0, 3) else cw)[x]
    assert 1 <= m.max() <= 2
    assert max(w+cw)**2 * 4 < d
    zeta = F(z, d*d)
    # Leaf sum after pairing the physical tensor with three exterior vectors.
    for j in range(4):
        e = sum((d*one[j][i] - z*(cw if j in (0, 3) else w)[i])**2 for i in range(N))
        assert 10**24 * e <= 9*z*z*d
    assert max(sum(x*x for x in r) for r in (w,cw)) < 4*d
    j0 = sum(w[l]*cw[l] for l in range(N) if C[l] == 0)
    assert sum(w[l]*cw[l] for l in range(N) if C[l]==1)*2==d-j0
    gamma = F(3*j0-d, 2*d)
    assert 0 < gamma <= GAMMA
    print('zeta', zeta, 'gamma', float(gamma), flush=True)
    # R = physical/zeta - sum of the three coherent terms.
    u = np.array([Q*x*y//d for x in cw for y in cw], dtype=Z)
    v = np.array([Q*x*y//d for x in w for y in w], dtype=Z)
    f = raw(u[:, None], v[None, :]).reshape((N,)*4).transpose(0, 2, 3, 1)
    m *= Q*d*d//z
    m -= 3*f
    a = np.array(C, dtype=np.int8)
    bad = (a[:,None,None,None]-a[None,:,None,None]-a[None,None,:,None]+a[None,None,None,:]) % 3 != 0
    m[bad] = 0
    # The two pair products have errors below one quantum, values <=1/4.
    E = 6*sqrtup(int(m.size-np.count_nonzero(bad)))
    return Ball(m, e=E), d, zeta, gamma


def phase(w, d, q):
    def coord(x, c):
        if c % 3 == 0:
            return isqrt(x*x*Q*Q//d), 0
        r = -isqrt(x*x*Q*Q//(4*d))
        h = isqrt(3*x*x*Q*Q//(4*d))
        return r, h if c%3 == 1 else -h
    p = [coord(x, j*q) for x, j in zip(w, C)]
    return Ball(np.array([v[0] for v in p], dtype=Z),
                np.array([v[1] for v in p], dtype=Z) if q % 3 else None, sqrtup(2*N))

def axis(a, idx, b, ub):
    # Multiply one index by b. A one-column b deletes the index.
    r = a.r.ndim
    t = list(range(r))
    t.append(t.pop(idx))
    v = a.perm(t).reshape(-1, N)
    x = mul(v, b.reshape(N, -1), ub=ub)
    if b.r.ndim == 1:
        return x.reshape((N,)*(r-1))
    return x.reshape((N,)*r).perm([t.index(j) for j in range(r)])


class Network:
    def __init__(self):
        w, c, X, Y = metric()
        self.R, d, self.zeta, self.gamma = residual(w,c)
        self.gauges = (X, Y, Y, X)
        self.fields = [[phase(b, d, s*i) for i in range(3)]
                       for b, s in zip((w, c, c, w), (1,-1,-1,1))]
        self.cache = {}

    @lru_cache(None)
    def project(self, t):
        # Positions -1 are open. Their original order is preserved.
        for j in range(3, -1, -1):
            if t[j] != -1:
                u = t[:j] + (-1,) + t[j+1:]
                idx = t[:j].count(-1)
                p = self.fields[j][t[j]]
                return axis(self.project(u), idx, p, p.norm())
        return self.R

    def local(self, t):
        if t in self.cache:
            return self.cache[t]
        a = self.project(t)
        i = 0
        for j in range(4):
            if t[j] == -1:
                a = axis(a, i, self.gauges[j], 3*Q//2)
                i += 1
        a = a.scaled(10**8, price(t))
        self.cache[t] = a
        return a

    def check_sites(self):
        for k in range(5):
            n = 0
            for t in product((-1,0,1,2), repeat=4):
                if t.count(-1) != k:
                    continue
                assert price(t) == price(t[::-1])
                a = self.local(t)
                m = N**t[:2].count(-1)
                b = a.reshape(m, -1)
                if k == 4:
                    # Row charge C(l)-C(o) equals column charge C(z)-C(i).
                    q = np.array([(x-y) % 3 for x in C for y in C])
                    assert b.i is None and not b.r[q[:,None] != q].any()
                    for j in range(3):
                        v = np.flatnonzero(q == j)
                        op(Ball(b.r[np.ix_(v,v)], e=b.e), Q, ('full', j))
                else:
                    op(b, Q, t)
                n += 1
            print('degree', k, 'checks', n, flush=True)

    def check_pairs(self):
        d = pairs()
        for j, k in d:
            # The vertical bound follows by reflecting across the anti-diagonal.
            x, y = word(j), word(k)
            # Horizontal. Inputs L,O and outputs Z,I.
            a = self.local(x)
            b = self.local(y)
            m = N**x[:2].count(-1)
            n = N if x[3] == -1 else 1
            p = N if y[1] == -1 else 1
            q = N**y[2:].count(-1)
            A = a.reshape(m, N, n).perm((0, 2, 1)).reshape(m*n, N)
            B = b.reshape(N, p*q)
            t = mul(A, B).reshape(m, n, p, q).perm((0, 2, 1, 3)).reshape(m*p, n*q)
            op(t, d[j, k]*Q//1000, ('pair', j, k))
        print('pairs', len(d), flush=True)

    def check_corners(self):
        # The even indices end in two free outputs. The odd indices
        # end with the transverse output only. All colour slots use 0.
        def arm(side):
            if side == 0:
                end = self.local((-1,0,0,-1))
                run = self.local((-1,0,-1,-1))
            else:
                end = self.local((0,-1,-1,0))
                run = self.local((0,-1,-1,-1)).perm((0,2,1))
            H = [Ball(Q*I), mul(end,end.perm((1,0)))]
            for _ in range(2,len(CORNER)):
                v = axis(run,1,H[-2],Q)
                H.append(mul(v.reshape(N,-1),run.reshape(N,-1).perm((1,0)),Q,Q))
            return H

        root = self.local((0,0,-1,-1))
        right, down = arm(0), arm(1)
        for j, A in enumerate(right):
            for k, B in enumerate(down):
                if j == k == 0:
                    assert CORNER[j][k] == 1000
                    continue
                v = mul(mul(A,root,Q,Q),B,Q,Q)
                z = mul(v.reshape(1,-1),root.reshape(-1,1))
                assert z.norm()*10**6 <= CORNER[j][k]**2*Q, (j,k,z.norm()/Q)
        print('corner bounds',len(right)*len(down),flush=True)


def sym(st):
    """Use the two geometric symmetries and simultaneous colour conjugation."""
    forms = []
    for a, b in [(1,1024), (-1024,-1)]:
        v = [((x*a+y*b), z) for (x, y), z in st.items()]
        p = min(x for x, z in v)
        for j in (1, -1):
            forms.append(tuple(sorted((x-p, j*z % 3 if z > 0 else z) for x, z in v)))
    return min(forms)


def tensor_sites(key):
    st = dict(key)
    return {x: tuple(st.get(x+h, 0) for h in D) for x,t in key if t < 0}


def evaluate(net, key):
    """Join two neighbours on all shared bonds. Keep at most four indices."""
    s = tensor_sites(key)
    nodes = {p: ([(min(p,p+d),max(p,p+d)) for d,v in zip(D,h) if v==-1],
                 net.local(h)) for p,h in s.items()}
    value = prod((F(price(h),10**8) for h in s.values()), start=F(1))
    while nodes:
        # Scalars can be removed even for a disconnected graph.
        for p in list(nodes):
            if not nodes[p][0]:
                value *= F(nodes.pop(p)[1].norm(), Q)
        if not nodes:
            break
        options = []
        for i,(a,_) in nodes.items():
            for j,(b,_) in nodes.items():
                if i>=j:
                    continue
                n = len(set(a) & set(b))
                size = len(a)+len(b)-2*n
                if n and size<=4 and size+n<=5:
                    options.append((size, size+n, i, j))
        if not options:
            return None
        _,_,i,j = min(options)
        a,A = nodes.pop(i)
        b,B = nodes.pop(j)
        shared = sorted(set(a) & set(b))
        u = [e for e in a if e not in b]
        v = [e for e in b if e not in a]
        x = A.perm([a.index(e) for e in u+shared]).reshape(N**len(u),-1)
        y = B.perm([b.index(e) for e in shared+v]).reshape(-1,N**len(v))
        nodes[i] = (u+v, mul(x,y).reshape(*((N,)*len(u+v) or (1,))))
    return value


def bonds(key):
    # cover.cpp verifies that all neighbours of recorded deviations are known.
    st = dict(key)
    return sum(1 for p,x in key if x>0 for h in D
               if st.get(p+h,0)==0 or h>0 and st[p+h]>0 and st[p+h]!=x)


def read(path):
    # The histogram comes from the integer recursion, which must be run separately.
    patterns = []
    power = list(powers())
    def upper(i):
        q, j = divmod(i, 4096)
        return F(power[j], 1 << (32-q))
    sums = [F(), F()]
    nodes, records, count = 0, 0, 0
    cutoff = None
    tested_local = False
    for line in Path(path).read_text(encoding='ascii').splitlines():
        e = line.split()
        if e[0] == 'local':
            assert list(map(int,e[1:])) == [60680,124552,4294953644] and 4294953644 < 1<<32
            tested_local = True
        elif e[0] == 'run':
            assert len(e) == 3 and int(e[1]) == 123 and cutoff is None
            cutoff = int(e[2])
        elif e[0] == 'nodes':
            nodes, records = int(e[1]), int(e[3])
        elif e[0] == 'p':
            st = {}
            for t in e[2:]:
                x,y,v = map(int,t.split(','))
                assert max(abs(x),abs(y)) <= 123 and v in (1,3,4) and (x,y) not in st
                st[x,y] = v-2
            assert min((x+y,y) for x,y in st)==(0,0)
            t = int(e[1])
            assert -27*65536 <= t <= 0
            patterns.append((upper(divup(t,16)),st))
        elif e[0] == 'b':
            v = upper(-4*int(e[1]))
            assert len(e)==4 and int(e[1]) >= 0
            for j,l in enumerate(e[2:]):
                assert int(l)>=0
                # Bin multiplicities are in units of 2^-32.
                sums[j] += v*F(int(l), 1<<32)
                count += int(l)
        else:
            raise ValueError(line)
    assert tested_local and len(patterns) == records == 32
    assert cutoff == -41*65536 and nodes == 29262114
    assert 0 < count <= (nodes-records)*(1<<32)
    initial = upper(divup(-329564,16))+2*upper(divup(-724954,16))
    assert initial < F('.032')
    for i in range(256):
        if word(i).count(0)==3:
            assert price(word(i)) >= 19000
    assert initial*F('6e-12')/F('.00019') < F('.0011e-6')
    return patterns, sums


def verify(net, path):
    patterns, sums = read(path)
    cache = {}
    exact = F()
    for old,st in patterns:
        key = sym(st)
        if key not in cache:
            cache[key] = evaluate(net,key)
        a = cache[key]
        if a is None:
            assert len(key)==9 and all(x==-1 for p,x in key)
            exact += old
        else:
            exponent = int(any(x>0 for p,x in key))
            exact += min(old, a*net.gamma**bonds(key)*(1 << exponent))
    total = exact + sum(sums) + F('.0011e-6')
    print('recorded shapes',len(cache),'fully contracted',sum(x is not None for x in cache.values()),flush=True)
    print('upper contributions * 1e6', *[float(x*10**6) for x in (exact,*sums)], flush=True)
    print('total with leaves * 1e6',float(total*10**6),flush=True)
    assert len(cache)==22 and sum(x is None for x in cache.values())==1
    assert exact < F('18.061192e-6')
    assert sums[0] < F('.240511e-6') and sums[1] < F('.531255e-6')
    assert total < F('18.835e-6')
    l = F('1.5320888862379560704')
    h = l + F('1e-19')
    assert l > 1 and l**3-3*l+1 < 0 < h**3-3*h+1
    b = (1+4*l**3)/(1+h*h)**2
    assert net.zeta < b**12*(1+F('43.828e-6'))
    assert (F('43.828e-6')+total)/12 < F('5.222e-6')
    print('PASS 03 upper')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    init(sys.argv[1], int(sys.argv[3]) if len(sys.argv)>3 else 4)
    net = Network()
    net.check_sites()
    net.check_pairs()
    net.check_corners()
    if sys.argv[2]!='-':verify(net, sys.argv[2])
