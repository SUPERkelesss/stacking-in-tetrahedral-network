"""Rational matrix bounds in the 03 polygon proof.

Use the fixed-point Ball operations of fixed03.py. Floating-point SVD and
Cholesky only suggest witnesses for integer tests.
"""
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from pathlib import Path
import sys

import numpy as np

from walks import FEE, OPEN, verify as walks
from boundary import site, low, M, EDGE, LOW, HIGH, INWARD
from fixed03 import (Q,N,Z,C,I, Ball, mul, raw, axis, sqrtup, sq, divup, init,
                    candidate, op, metric, residual, gate, phase)


def quantum(x):
    # x in multiples of 1e-12
    return divup(x*Q,10**12)


def load_tensors(w,c,d,z):
    # T_0 and T_0 - P_0. c,b,b,c for the four slots of P_0.
    T = np.zeros((N,)*4, dtype=Z)
    a = Q*z.denominator//z.numerator
    for t in gate():
        T[t] += a
    u,v = (np.array([Q*x*y//d for x in g for y in g],dtype=Z) for g in (c,w))
    P = raw(u[:,None],v[None,:]).reshape((N,)*4).transpose(0,2,3,1)
    return Ball(T,e=2*N*N), Ball(T-P,e=4*N*N)


def project(a, fields, t):
    i = 0
    for j,v in enumerate(t):
        if v:
            h = fields[j][v-1]
            a = axis(a,i,h,h.norm())
        else:
            i += 1
    return a


class Square:
    def __init__(self):
        w,c,X,Y = metric()
        self.gauge = (X,Y,Y,X)
        R,d,z,gamma = residual(w,c)
        self.fields = [[phase(x,d,j*q) for q in range(3)]
                       for x,j in zip((w,c,c,w),(1,-1,-1,1))]
        T,B = load_tensors(w,c,d,z)
        print('sizes', *(round(a.norm()/Q,7) for a in (T,B,R)),flush=True)
        assert all(a.norm() <= 12*Q for a in (T,B,R))
        assert all(h.norm()*1000 < 1001*Q for hs in self.fields for h in hs)
        assert min(w+c)**2*10**16 > d
        for t in product((0,1),repeat=4):
            if sum(t)!=2:
                continue
            a = project(B,self.fields,t)
            cap = 73 if t[0]==t[3] else 6
            print('double',t,round(a.norm()/Q,6),flush=True)
            assert 100*a.norm() < cap*Q
        l = F('1.5320888862379560704')
        h = l+F('1e-19')
        assert l>1 and l**3-3*l+1 < 0 < h**3-3*h+1
        assert z*(1+F('1e-16')) < ((1+4*l**3)/(1+h*h)**2)**12*(1+F('43.828e-6'))
        # Neighbouring colours agree throughout the expansion.
        # Move to the exact fixed point, as justified in the text.
        T.e += quantum(1)
        B.e += quantum(130)
        R.e += quantum(390)
        self.T = T
        self.B = B
        self.R = R
        for hs in self.fields:
            for h in hs:
                h.e += quantum(31)

    @lru_cache(None)
    def partial(self, boundary, t):
        if not any(t):
            return self.B if boundary else self.R
        j = max(i for i,x in enumerate(t) if x)
        u = t[:j]+(0,)+t[j+1:]
        h = self.fields[j][t[j]-1]
        return axis(self.partial(boundary,u),t[:j].count(0),h,h.norm())

    @lru_cache(None)
    def local(self,boundary,t):
        a = self.partial(boundary,t)
        i = 0
        for j,v in enumerate(t):
            if not v:
                a = axis(a,i,self.gauge[j],3*Q//2)
                i += 1
        cap = site(0,t,int(boundary))
        return a.scaled(M,cap)

    def sites(self):
        for mode in (0,1):
            total = 0
            for k in range(5):
                for t in product(range(4),repeat=4):
                    if t.count(0)!=k or (mode and 1 not in t):
                        continue
                    if not mode and not low(t):
                        continue  # an R is born with an entire pair of residuals
                    if mode and t.count(1)>=3:
                        continue # exact fixed point
                    a = self.local(mode,t).reshape(N**t[:2].count(0),-1)
                    if k<4:
                        op(a,Q,(mode,t))
                    else:
                        q = np.array([(x-y)%3 for x in C for y in C])
                        assert a.i is None and not a.r[q[:,None]!=q].any()
                        for label in range(3):
                            u = np.flatnonzero(q==label)
                            op(Ball(a.r[np.ix_(u,u)],e=a.e),Q,('full',label))
                    total += 1
                print('mode',mode,'through degree',k,'checks',total,flush=True)


def psd(a,e):
    """Verify positivity of a real symmetric midpoint within spectral error e."""
    assert np.array_equal(a,a.T)
    b = a-(e+4096)*np.eye(a.shape[0],dtype=Z)
    s = candidate(np.linalg.cholesky(b/Q))
    assert sqrtup(sq(b-raw(s.r,s.r.T))) + len(a) <= 4096


def split(d,symmetric=False):
    """Prove the existence of a factorization through a contraction."""
    assert d.i is None
    u,v,w = np.linalg.svd(d.float())
    def proposal(p):
        g = candidate((p*v)@p.T+1.e-5*np.eye(N)).r
        g = (g+g.T)//2
        psd(Q*I-g,0)
        return g
    x = proposal(u)
    y = x if symmetric else proposal(w.T)
    psd(np.block([[x,d.r],[d.r.T,y]]),d.e)
    return Ball(x),Ball(y)


def star(a):
    return a.perm((1,0)).conj()


def assemble(a,h=None):
    # a normalized site, parent first, then continuation, then transverse.
    if h is None:
        b = a
    elif a.r.ndim == 2:
        b = mul(a,h,Q,Q)
    else:
        assert a.r.ndim == 3
        b = axis(a,1,h,Q)
    return mul(b.reshape(N,-1),star(a.reshape(N,-1)),Q,Q)


def arms(net,side,o):
    def word(m,n):
        return (0,1,m,n) if side==0 else (1,0,n,m)
    def tensor(m,n):
        a = net.local(1,word(m,n))
        return a.perm((0,2,1)) if side and m==n==0 else a
    def extend(series):
        return [assemble(tensor(0,n),h) for n in DIRS for h in series]
    def terminal():
        return [assemble(tensor(m,n)) for m,n in product(DIRS,repeat=2) if (m,n)!=(1,1)]
    first = [split(tensor(1,0),True)[0],assemble(tensor(1,2)),assemble(tensor(1,3))]
    seed = [Ball(Q*I)]
    second = extend(first)
    rest = terminal()+[o]
    return [first,second,extend(second),extend(extend(extend(seed))),seed,rest,extend(rest)+[o]]


DIRS = range(4)


def corners(net):
    straight = net.partial(1,(0,1,0,1))
    straight = axis(straight,0,net.gauge[0],3*Q//2)
    straight = axis(straight,1,net.gauge[2],3*Q//2)
    assert 771000000*M < EDGE**2
    opposed = split(straight.scaled(M,771000000))
    k = net.local(1,(1,1,0,0))
    assert k.norm()<=Q and k.i is None
    series = [arms(net,j,opposed[j]) for j in (0,1)]
    caps = FEE+OPEN
    for side in (0,1):
        print('arm sizes',side,[len(t) for t in series[side]],flush=True)
        for colour in (2,3):
            t = (1,1,0,colour) if side==0 else (1,1,colour,0)
            s = net.local(1,t).reshape(N,1)
            assert s.norm() <= Q
            for group,cap in zip(series[side],caps):
                for h in group:
                    a = mul(mul(s.perm((1,0)),h,Q,Q),s.conj(),Q,Q)
                    assert a.norm()*10**6 <= cap**2*Q, (t,cap,a.norm()/Q)
    def stack(vs):
        u = np.stack([v.r.ravel() for v in vs])
        w = np.stack([(v.i if v.i is not None else 0*I).ravel() for v in vs])
        return u,w,max(v.e for v in vs)
    # Only real parts of the bilinear pairings are needed.
    for g,c in zip(series[0],caps):
        a,b,e = stack([mul(mul(star(k),u,Q,Q),k,Q,Q) for u in g])
        row = []
        for z,d in zip(series[1],caps):
            p,q,f = stack(z)
            # True Frobenius norms <= 1 and <= 8 respectively.
            w = int((raw(a,p.T)-raw(b,q.T)).max())+8*e+f+divup(e*f)+2
            assert w*10**12 <= Q*(c*d)**2, (c,d,w/Q)
            row.append(sqrtup(divup(w*10**8)))
        print('corner',c,*row,flush=True)

STEP = ((-1,0),(0,-1),(1,0),(0,1))


def add(p,e):
    return (p[0]+e[0],p[1]+e[1])


def shape_key(g):
    u,v = (min(h) for h in zip(*g))
    return tuple(sorted((x-u,y-v) for x,y in g))


def steps(g):
    # Clockwise, starting with east.
    d = STEP[2:]+STEP[:2]
    corners = ((0,0),(1,0),(1,1),(0,1))
    along = {}
    for p in g:
        assert sum(add(p,e) in g for e in d)>=2
        for j,e in enumerate(d):
            if add(p,d[j-1]) not in g:
                q = add(p,corners[j])
                assert q not in along
                along[q] = j
    # Check connectivity and that the boundary consists of one simple circuit.
    todo = [min(g)]
    used = set(todo)
    while todo:
        p = todo.pop()
        for e in d:
            q = add(p,e)
            if q in g and q not in used:
                todo.append(q)
                used.add(q)
    assert used==g
    p = a = min(along)
    walk = []
    while along:
        j = along.pop(p)
        walk.append(j)
        p = add(p,d[j])
    assert p==a
    return walk


def value(walk):
    ts = []
    for i,v in enumerate(walk):
        if v!=walk[i-1]:
            w = (v-walk[i-1])%4
            assert w in (1,3)
            ts.append((i,v,int(w==1)))
    p = F(1)
    bal = [0,0]
    for h,(i,v,u) in enumerate(ts):
        j,_,w = ts[(h+1)%len(ts)]
        s = (j-i)%len(walk)-u-w
        assert s>=0
        low = (v%2==0)==bool(u)
        bal[int(low)] += 2*u-1
        if u:
            p *= F(LOW if low else HIGH,M)
        else:
            p *= F(INWARD[0 if low else 1],M)
        p *= F(EDGE,M)**s
        if u*w:
            p *= F(FEE[min(s,3)],1000)
        elif u+w and low:
            p *= F(OPEN[min(s,2)],1000)
    assert bal == [2,2]
    return p


def contract(net,g):
    v = sorted(g,key=lambda p:p[::-1])
    arrays = []
    wires = []
    factor = F(1)
    for p in v:
        u = [add(p,e) for e in STEP]
        k = tuple(int(x not in g) for x in u)
        wires.append([tuple(sorted((p,x))) for x in u if x in g])
        if any(k):
            a = net.partial(1,k)
        else:
            factor *= 8
            a = net.T.scaled(1,8)
        arrays.append(a)
    while len(wires)>1:
        def key(i,j):
            u,v = set(wires[i]),set(wires[j])
            return (not (u&v),len(u^v),len(u|v),i,j)
        _,r,k,i,j = min(key(i,j) for i in range(len(wires)) for j in range(i))
        assert k<=5 and r<=4
        u,v = wires.pop(i),wires.pop(j)
        a,b = arrays.pop(i),arrays.pop(j)
        both = [e for e in u if e in v]
        l,h = [e for e in u if e not in v],[e for e in v if e not in u]
        assert both
        x = a.perm([u.index(e) for e in l+both]).reshape(N**len(l),-1)
        y = b.perm([v.index(e) for e in both+h]).reshape(-1,N**len(h))
        wires.append(l+h)
        arrays.append(mul(x,y).reshape(*((N,)*r or (1,))))
    assert wires==[[]]
    return factor*F(arrays[0].norm(),Q)


def shorts(net):
    paid = old = F()
    used = set()
    lines = Path(__file__).with_name('shapes.txt').read_text(encoding='ascii').splitlines()
    for i,line in enumerate(lines,1):
        g = {(x,y) for y,row in enumerate(line.split('/')) for x,c in enumerate(row) if c=='x'}
        reflected = {(-y,-x) for x,y in g}
        h = {shape_key(g),shape_key(reflected)}
        assert not used & h
        used.update(h)
        p = value(steps(g))
        assert value(steps(reflected))==p
        a = contract(net,g)
        old += p*len(h)
        paid += min(p,a)*len(h)
        if i<=4 or i%8==0:
            print('direct',i,'shapes',len(used),'old',float(old*10**6),
                  'new',float(paid*10**6),flush=True)
    print('saved per million',float((old-paid)*10**6),flush=True)
    return old,paid


def verify(path,threads):
    import boundary
    boundary.boundary()
    boundary.verify()
    walk = walks()
    init(path,threads)
    net = Square()
    net.sites()
    corners(net)
    old, paid = shorts(net)
    assert old > F('41.9994e-6') and paid < F('18.0591e-6')
    assert walk - old + paid < F('18.833e-6')
    assert (F('43.828e-6') + walk - old + paid)/12 < F('5.222e-6')
    print('PASS 03 polygon bound')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    verify(sys.argv[1], int(sys.argv[2]) if len(sys.argv)>2 else 4)
