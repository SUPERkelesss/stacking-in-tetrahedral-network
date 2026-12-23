"""Hand checks for the chain proof of the 03 lower bound.
Finite matrices of order <=7 and rational scalar inequalities only.
Box centres and radii in units 1/S. No floating point decisions.
"""
from fractions import Fraction as F
from itertools import combinations_with_replacement, product
from math import isqrt, comb
import numpy as np

if not __debug__:
    raise RuntimeError('run with assertions enabled')
S = 10**15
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
    v = [0, c, F(-1, 2), 0]
    w = [1, 0, -F(158, 100000)/c**2, F(760, 1000000)/c**3]
    ix = np.indices((2,)*3).sum(0)
    E, V, W = [stack([value(a) for a in t])[ix] for t in
               ([1, 0, 0, 0], v, w)]
    if not trial:
        return kron(E, E)+kron(V, V), kron(W, W)
    r = value(F("1.53208888623795"), F("1.53208888623796"))
    for x,c in zip(r.bounds(),(-1,1)):
        assert c*(x**3-3*x+1)>0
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

    if n==8:
        r = [5103470,6250339,1359616264,-66775,-4640138,43809971,-21752905]
        t = [r[j-1] for j in (4,2,6,1,5,3,7)]
    else:
        r = [4929635,4929635,1343906968]
        t = [-97873,-97873,42889573]
    unit = S//10**11
    radius = [0]+[8*unit]*(n-1)
    f,g = [Box([S]+[x*unit for x in v],radius) for v in [r,t]]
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
    def square(g):
        return stack([stack([value(F(x, 1000)) for x in r]) for r in g])

    def tri(data):
        return square([[0]*i+r for i,r in enumerate(data)])

    def dual(g):
        n = len(g.m)
        assert not g.r.any()
        u = [[F(x,S) for x in g.m[i]]+[F(i==j) for j in range(n)]
             for i in range(n)]
        for i in range(n):
            u[i] = [x/u[i][i] for x in u[i]]
            for j in range(n):
                if i != j:
                    u[j] = [x-u[j][i]*y for x,y in zip(u[j],u[i])]
        return stack([stack([value(x) for x in row])
                      for row in zip(*(r[n:] for r in u))])

    if not trial:
        x = square([[1401,-68,-136],[-68,1401,-136],[-158,-158,887]])
        y = dual(x)
        return ((x,x),(y,y)), ((y,y),(x,x))

    x = tri([[926,107,-45,-11,45,-57,-34],[1004,78,-116,-9,-114,3],
             [824,56,-91,0,28],[1082,-40,61,32],[999,113,1],[1207,-30],[999]])
    z = tri([[783,-3,-74,23,-33,54,-19],[771,-6,-15,4,-35,13],
             [333,-4,66,11,116],[321,-39,852,-56],[189,168,287],[942,-13],[419]])
    w = tri([[322,-35,854,56,-42,-9,-59],[770,4,0,2,-6,11],
             [957,-6,35,8,41],[781,-30,-73,-15],[197,110,306],[315,14],[419]])
    y = dual(x)
    return ((x,z),(y,w)), ((y,dual(z)),(x,dual(w)))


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



def transpose(u):
    return Box(u.m.T, u.r.T)


def trace(u):
    return Box(u.m.trace(), u.r.trace())


def stats(T, trial):
    # Chain lengths count internal vertices only.
    g, dual = gauges(trial)
    d, rho = (F('.112'), F('.962')) if trial else (F('.064'), F(0))
    U = [u[1:,1:,0] for u in T]
    for i, t in enumerate(T):
        b = []
        for pat in product(range(2 if trial else 1), repeat=3):
            v = t[1:,1:,1:]
            for j, h in enumerate(pat):
                v = change(v, g[i][h], j)
            b.append(F(norm(v), S))
        n = len(U[i].m)
        I = Box(np.diag(obj([S]*n)))
        v = I
        hs = []
        for l in range(1,14):
            j = (i+l+1)%2
            v = v@(U[1-j]*value(1/d))
            h = dual[i][int(l==1)]@v@transpose(dual[j][int(l==1)])
            if l == 1:
                one = F(norm(h),S)*d
            else:
                hs.append(F(norm(h,True),S)*d)
            if l%2 == 0 and l>=6:
                assert max(map(abs,trace(h).bounds())) < (1 if l<12 else F('.80'))
            if l == 10:
                ten = h
            if l == 12:
                diff = h+ten*value(-rho)
        e = F(norm(diff,True),S)
        print('side',i,'trivalent',round(float(max(b)),7),
              'one',round(float(one),7),'chain',round(float(max(hs)),7),
              'difference', round(float(e),7))
        B,A,L,E = (('.7378','.2078','.1825','.0188') if trial else
                   ('.660','.181','.104','.13'))
        assert max(b)<F(B) and one<F(A) and max(hs)<F(L) and e<F(E)
        assert rho+F(E)*F(L)/d < 1 and F(L)>d


def short(T, z):
    lo, hi = z.bounds()
    assert lo > 1
    l, h = lo-1, hi-1
    vacuum = ((l-l*l/2)*N/2, h*N/2)
    P,Q = T
    U,V = [t[1:,1:,0] for t in T]
    v = V@U
    w = v@v
    x = w@v
    hexagon = trace(x).bounds()
    decagon = trace(x@w).bounds()
    t = P[1:,1:,1:]
    for i in (1,2):
        t = change(t, transpose(w), i)
    double = (t*Q[1:,1:,1:])
    double = Box(double.m.sum(), double.r.sum()).bounds()
    print('vacuum, hexagon, decagon, theta, per million',
          [[round(float(c),9) for c in r] for r in [vacuum]+[
               tuple(N*f*c/2 for c in r) for r,f in
               [(hexagon,1),(decagon,3),(double,3)]]])
    def star(P,Q,U,V):
        # Spoke endpoints Q are joined in pairs by P-Q-P chains.
        r = U@V@U
        d = Q[1:,1:,1:]@r
        z = Box(0)
        for i,j,k in combinations_with_replacement(range(len(U.m)),3):
            f = 1 if i==k else (3 if i==j or j==k else 6)
            z = z+value(f)*P[i+1,j+1,k+1]*trace(d[i]@d[j]@d[k])
        return z
    stars = (star(P,Q,U,V)+star(Q,P,V,U)).bounds()
    return vacuum,hexagon,decagon,double,stars

Q = F('.916')
DELTA = F('.00005')
SAVING = F('.9')
BOOST = F('1.0001')
TRIAL = tuple(map(F, ('.208','.738','.1121','.1541','12.22','.000044')))
NORM = tuple(map(F, ('.19','.665','.065','.127','30','.000004')))


def prices():
    a,b,d = TRIAL[:3]
    w = [(),(2,),(3,),(0,2),(0,3),(2,2),(2,3),(3,3)]
    g = [10000,7653,8393,1113,2065,7443,7571,8285]
    def G(t):
        if not any(t):
            return F(1)
        if len(t)==3:
            return [0,a*(d/a)**t.count(2),b][sum(int(x>0) for x in t)-1]
        return F(g[w.index(tuple(sorted(t)))],10000)
    for u in product([0,2,3],repeat=3):
        for j in range(4):
            t = u[:j]
            assert G(t)<=Q**sum(int(x>0) for x in t)
            if not any(t) and j<3:
                for x in [0,2,3]:
                    assert G(t+(x,))<=G((x,))
    for i,t in enumerate(w[1:],1):
        ratios = []
        for h in combinations_with_replacement(w[:i+1],3-len(t)):
            v = 0
            for p in product([0,1], repeat=len(h)):
                k = sum(int(x>0) for x in t)+sum(p)
                if k<2:
                    continue
                q = G(t+tuple(3*x for x in p))
                for u,x in zip(h,p):
                    q *= G(u+(k*x,))/G(u)
                v += q
            ratios.append(v/G(t))
        print('word',t,'checks',len(ratios),'worst',float(max(ratios)))
        assert max(ratios)<F('.999')
    x,y,z = NORM[:3]
    assert y<=b and all(x*(z/x)**i<=a*(d/a)**i for i in range(3))


def moment(j):
    return sum(comb(j,i)**2*comb(2*i,i) for i in range(j+1))


def winding(m):
    n = m+3
    u = F(0)
    for l in range(1,n//3+1):
        t = n-3*l
        v = sum(comb(j+l-1,j)*moment(j)*comb(t-j-i+l-1,t-j-i)
                *comb(2*l+2*j+i-1,i)*(-2)**i
                for j in range(t+1) for i in range(t-j+1))
        u += F(v*comb(2*l,l-1)*(-1)**(l-1),2*l)
    return u


def walk(m):
    n = m+3
    # tr of all closed nonbacktracking walks with cyclic junction.
    v = [2]
    w = [-4,1]
    for k in range(2,n+1):
        v,w = w,[x-4*y-4*z for x,y,z in zip([0]+w,w+[0],v+[0,0])]
    return 1+sum(x*moment(j) for j,x in enumerate(w))


def tail(trial):
    a,b,d,p,f,z = TRIAL if trial else NORM
    if trial:
        A,B,D,L = map(F,('.2078','.7378','.112','.1825'))
    else:
        A,B,D,L = map(F,('.181','.660','.064','.104'))
    assert (BOOST*A<a and BOOST*B<b and BOOST*D<d and BOOST*L<SAVING*a)
    assert BOOST*(1-DELTA)>1
    assert a*b<=f*d*d
    for i in range(3):
        x = a*(d/a)**i
        assert a*a*(d/a)**(2-i)*max((x+b*Q)**2,x*x+b*b)<p*p
    assert [winding(m)*2 for m in range(8)]==[1,0,3,2,15,24,122,270]
    assert [walk(m) for m in range(8,11)]==[45804,169458,634452]
    w = [winding(m) for m in range(8)]+[F(walk(m),4*(m+3)) for m in [8,9]]
    c = F(walk(10)+4*2**13,4*13)
    def series(t,first=0,deg=0):
        # Sum W_m t^m multiplied by (m+6)^deg, degree <= 2.
        r = 4*t
        assert 0<r<1
        sums = [1/(1-r), r/(1-r)**2, r*(1+r)/(1-r)**3]
        y = sum(sums[j]*comb(deg,j)*16**(deg-j) for j in range(deg+1))
        return d**6*(sum(w[m]*t**m*(m+6)**deg for m in range(first,10))
                     +c*t**10*y)
    factor = 1+z*f
    t = factor*p
    root = (1+2*a/(1-2*d))*(b*z*z+f*factor**5*series(t,0,1)/3)
    # A polygon with 2(m+3) edges encloses at most (m+6)^2 sites.
    anchor = factor**6*series(t,0,2)+3*a*z*z+b*z**3
    tail0 = series(p,4)+d**12+3*a**11*b**2*(d/a)**8
    assert (F(".962")*SAVING**2+F(".0188")*F(".1825")/F(".112") < SAVING**2
            and F(".13")*F(".104")/F(".064") < SAVING**2)
    print('root, anchor, polygons, error x1e6',list(map(float,(
        root*N,anchor*N,tail0*N,(SAVING**2*(tail0+F(3,2)*z*z))*N))))
    limits = ('42.31','42.77','.01451') if trial else ('3.52','1.52','.000215')
    assert all(N*x<F(y) for x,y in zip((root,anchor,tail0),limits))
    assert root<z and anchor<DELTA
    return (SAVING**2*(tail0+F(3,2)*z*z))*N

def main():
    prices()
    total = 0
    reported = 0
    for trial in (True,False):
        P,Q,z = centre(*tensors(trial))
        stats([P,Q],trial)
        vacuum,*terms = short([P,Q],z)
        sel = min if trial else max
        vals = [sel(vacuum)]
        for t,n,f in zip(terms,[6,10,10,13],[1,3,3,1]):
            vals.append(sel(N*f*x/(1+s*DELTA)**n/2 for s in [1,-1] for x in t))
        err = tail(trial)
        print('contributions', [float(x) for x in vals], float(err))
        sign = 1 if trial else -1
        claims = (['8.35263','.95930','.00038','.01842','-.00045','-.01411']
                  if trial else ['4.10180','-.01555','.000001','.000103',
                                 '.000001','.000194'])
        assert all(sign*(x-F(c))>0 for x,c in zip(vals+[-sign*err],claims))
        total += sign*sum(vals)-err
        reported += sign*sum(map(F,claims))
    assert total>reported>F('5.2296')
    print('PASS polygon lower bound, x 10^6 >',float(reported))


if __name__ == '__main__':
    main()
