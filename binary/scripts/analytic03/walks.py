"""Closed polygon estimate in Q[Z]/(Z^4 - Z^2 + 1), Z=exp(pi*i/6)."""
from fractions import Fraction as F
from functools import lru_cache

from boundary import M, EDGE, LOW, HIGH, INWARD

FEE = (700,330,190,310)
OPEN = (1000,700,450)

# Upper bounds on the rational functions, units of 1e-8.
UP = (
    (32585,14372,6139,3706,2708,2237,2092,2237,2708,3706,6139,14372),
    (14372,6972,4189,3075,2518,2243,2227,2518,3240,4784,8589,17036),
    (6139,4189,3298,2875,2620,2495,2587,3009,3896,5476,7814,8589),
    (3706,3075,2875,2857,2845,2853,3023,3481,4243,5105,5476,4784),
    (2708,2518,2620,2845,3021,3129,3312,3668,4088,4243,3896,3240),
    (2237,2243,2495,2853,3129,3265,3381,3560,3668,3481,3009,2518),
    (2092,2227,2587,3023,3312,3381,3371,3381,3312,3023,2587,2227)
)


class E:
    def __init__(self,a=0,b=0,c=0,d=0):
        self.v = (a,b,c,d)

    def __add__(self,t):
        if not isinstance(t,E):
            t = E(t)
        return E(*(a+b for a,b in zip(self.v,t.v)))

    __radd__ = __add__

    def __neg__(self):
        return E(*(-t for t in self.v))

    def __mul__(self,t):
        if not isinstance(t,E):
            return E(*(z*t for z in self.v))
        y = [0]*7
        for i,a in enumerate(self.v):
            for j,b in enumerate(t.v):
                y[i+j] += a*b
        for i in range(6,3,-1):
            y[i-2] += y[i]
            y[i-4] -= y[i]
        return E(*y[:4])

    __rmul__ = __mul__

    def positive(self):
        # a + b Z + d Z^3 real iff b = -2d, then a - d sqrt(3).
        a,b,c,d = self.v
        assert c==0 and b==-2*d
        if d>=0:
            return a>0 and a*a>3*d*d
        return a>=0 or a*a<3*d*d


def geom(x,n):
    s = E()
    for _ in range(n):
        s = x*s + 1
    return s


d = F(EDGE,M)
p,q = (F(v,M) for v in INWARD)
l,h = F(LOW,M)*p,F(HIGH,M)*q


@lru_cache(None)
def step(j,odd):
    z = E(1)
    for _ in range(j%12):
        z *= E(0,1)
    t = d*z
    g = geom(t,12)*(1/(1-d**12))

    def series(f):
        y = g*F(f[-1],1000)
        for a in f[-2::-1]:
            y = t*y+F(a,1000)
        return y

    a = (h if odd else l)*z*z*series(FEE)
    b = (h if odd else l)*z*(g if odd else series(OPEN))
    c = z*(series(OPEN) if odd else g)
    r = t*g
    if j==0:
        u,v = ((2,11) if odd else (5,8))
        m,n = ((5,8) if odd else (2,11))
        assert (m+(-u)*a+(-v)*b).positive() and (n+(-u)*c+(-v)*r).positive()
    return ((E(1),-c),(b,a*r+(-b)*c)),a,r


def mul(x,y):
    return tuple(tuple(x[i][0]*y[0][j]+x[i][1]*y[1][j] for j in range(2))
                 for i in range(2))


def verify():
    total = 0
    for i in range(12):
        for j in range(12):
            u = UP[i][j] if i<=6 else UP[12-i][-j%12]
            total += u
            P,B,C = ((E(1),E()),(E(),E(1))),E(1),E(1)
            for a,b in ((i,False),(j,True),(-i,False),(-j,True)):
                V,f,g = step(a,b)
                P,B,C = mul(P,V),B*f,C*g
            A = P[0][0]+P[1][1]
            den = A*A+(-2)*B*C
            assert (A+(-B)+(-C)).positive() and den.positive()
            assert (u*(p*q)**2*den+(-10**8)*A*B).positive()
    assert total==615924
    print('walks per million',F(total,14400))
    return F(total,144*10**8)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    verify()
