"""Small rational inequalities in the signed layer argument.

The proof uses the tables in paper/analytic/signed.tex. The code checks
the same sums of squares and two by two matrices, without exploring a
tree of deletions or generating configurations of a three-dimensional box.
"""
from itertools import product
from math import comb, prod
from fractions import Fraction as F
from check_surface_tables import P, mat, mm, numbers, receiver, trace

d = F('.996')
R, kappa = numbers('.47 .043')


class I:
    """Closed rational interval, used only on signed entries."""
    def __init__(self, x=0, y=None):
        if isinstance(x, I):
            self.a, self.b = x.a, x.b
        else:
            self.a = F(x)
            self.b = F(y) if y is not None else F(x)

    def __add__(self, x):
        x = I(x)
        return I(self.a+x.a, self.b+x.b)

    __radd__ = __add__

    def __neg__(self):
        return I(-self.b, -self.a)

    def __mul__(self, x):
        x = I(x)
        t = (self.a*x.a, self.a*x.b, self.b*x.a, self.b*x.b)
        return I(min(t), max(t))

    __rmul__ = __mul__

    def __truediv__(self, x):
        x = I(x)
        assert x.a*x.b > 0
        return self*I(1/x.b, 1/x.a)

    def __abs__(self):
        return max(abs(self.a), abs(self.b))


def check_root():
    def T(i, r):
        return sum(comb(i,j)*comb(4-i,k)*(-1)**(i-j)*prod([r]*(i-j+k))
                   for j in range(i+1) for k in range(5-i) if j+k in (0,1,4))
    lo, hi = numbers('.460811127189110 .460811127189112')
    assert T(1,lo) > 0 > T(1,hi)
    r = I(lo,hi)
    t = [I(1),I(0)] + [T(i,r)/T(0,r) for i in range(2,5)]
    assert t[2].b < 0 < min(t[3].a,t[4].a)
    assert T(0,r).a > F('1.965')*(1+hi**2)**2
    return t


t = check_root()
a,b,c = numbers('.104291 .330609 .226319')
assert all(abs(z)<m for z,m in zip(t[2:],(a,b,c)))

rows = [
    '0 .194 .076 .256 1.001 .153 -.155 .698 .331 .740 .857',
    '.47 .416 .221 .460 1.109 .177 -.168 .779 .457 .905 .975'
]
small = [
    '.0533 .0911 .0012 .0033 .0045 .0021 .00028 .100',
    '.343 .384 .212 .194 .093 .046 .018 .195'
]


def bits(n):
    return product((0,1),repeat=n)


def inverse(M):
    (p,u),(w,z) = M
    det = p*z-u*w
    return [[z/det,-u/det],[-w/det,p/det]]


def transform(M, k, n, shift):
    """Contract k legs against rows of M, n of them second rows."""
    i = [1]*n+[0]*(k-n)
    return sum(prod(M[x][y] for x,y in zip(i,j))*t[shift+sum(j)] for j in bits(k))


def layer(row):
    s,f,q,l,p,u,w,z,T,la,mu = numbers(row)
    assert q*q<l
    G = mat(1,q,l)
    M = [[p,u],[w,z]]
    N = list(zip(*inverse(M)))
    cube = [abs(transform(N,3,h,0))+s*abs(transform(N,3,h,1))
            for h in range(4)]
    receiver(3,cube,1,1)
    # Reception at a vertex with a previous mark
    assert l > f**2 and l**2 > (u*u+z*z)*f*f
    for h,g in [(0,1),(1,1),(2,1),(2,2)]:
        for i in range(4-h):
            for j in range(4-h-i):
                k = 3-h-i-j
                def entry(r,m):
                    return sum(comb(i,v)*f**v*(
                        abs(transform(M,k,r,g+v+m))
                        + (s*abs(transform(M,k,r,g+v+m+1)) if h else 0))
                               for v in range(i+1))
                cost = sum(comb(k,r)*prod(G[x][y] for x,y in zip(e,e2))
                           *entry(r,sum(e))*entry(r,sum(e2))
                           for r in range(k+1) for e in bits(j) for e2 in bits(j))
                goal = {(1,1):f,(2,1):q,(2,2):l}.get((h,g),T*la**i*mu**j)
                assert cost <= (d*goal)**2, (h,g,i,j,k,float(cost),float((d*goal)**2))
    return T,la,mu


def dot(x,M,y):
    return sum(x[i]*M[i][j]*y[j] for i,j in bits(2))


def short(row, spec):
    s,f,q,l,*_ = numbers(row)
    H,F1,J,O,B2,B3,B4,x = numbers(spec)
    A,B,C = a*s/d, (a+b*s)/d, (b+c*s)/d
    G = mat(1,q,l)
    G1 = mat(1,A+B*f,B+C*f)
    assert A+2*B*f+C*f*f <= H
    v = A+B*f,B+C*f
    assert dot(v,G,v)<=F1**2 and H<F1<f
    assert A+2*B*J+C*H*H <= J and 2*B<1
    assert 3*a*J+3*b*H*H+c*H**3<d*O
    def h(y):
        return (2*a*y+b*y*y, a+2*b*y+c*y*y)
    def M(y):
        return mat(a*y,a+b*y,b+c*y)
    def u(y):
        return 3*a*y+3*b*y*y+c*y**3
    pair=h((H+F1)/2)
    far=max((2*H+f)/3,(H+2*F1)/3)
    assert max(dot(pair,G1,pair),u(far)**2) < d**2*B2
    v=h(F1)
    L=mat(v[0]+A*v[1],A*v[0]+B*v[1],B*v[0]+C*v[1])
    z=mm(M(H),G1)
    p=[u(f)**3,u(f)*dot(h(f),G,h(f)),dot(v,mm(mm(G,M(f)),G),v),
       dot(v,L,v),trace(z,z,z)]
    assert max(p)<d**3*B3
    w=mm(M(F1),G1)
    assert trace(w,w,mm(M(F1),L)) < d**4*B4
    m=(a*f,a+b*f)
    assert 2*a*f+b*f*f < d*x
    assert dot(m,G,m)<(d*x)**2
    assert dot(m,mm(mm(G,mat(0,a,b)),G),m)<(d*x)**3
    loss=[3*a*H**2+b*H**3,a*(H**2+2*s*J)+b*s*H**2]
    return (O,B2,B3,B4),loss


def check_prices():
    tb=[layer(row) for row in rows]
    for n,i,j in [(4,3,6),(4,4,4),(5,5,2),(4,6,2),(4,7,1),(4,9,0)]:
        y,z=[T**n*la**i*mu**(2*j) for T,la,mu in tb]
        print('private and double', n,i,j, float(y/(R**n-z)))
        assert y+kappa*z < kappa*R**n
    xs,ys=zip(*(short(*z) for z in zip(rows,small)))
    for n,(y,z) in enumerate(zip(*xs),1):
        assert y+kappa*z < kappa*R**n
    for y,z in zip(*ys):
        assert y+kappa*z < F('.0032')
    assert max(tb[0][0],tb[1][0])<R
    # Two ending marked sites with an edge cut between them.
    assert F('.194')**2+kappa*F('.416')**2 < F('.05')
    # Product per full vertex of a path. Use the largest horizontal price.
    assert F('.679')**2 > F('.46')
    assert 2*(F('.461')+R)*(F('.461')+F('.679')) < (
        F('.9')*(1+F('.46')**2)*F('1.965')*d)


def surface():
    # Cyclic reordering places the extra U first in each of three factors.
    a0,b0,c0 = t[2:]
    H = mat(I(),I(1),b0/a0)
    G = mat(I(1),b0/a0,c0/a0)
    D = [mat(t[i],t[i+1],t[i+2]) for i in range(3)]
    P0 = [[F(1),F('-.3')],[F('.28'),F(1)]]
    P1 = inverse(P0)

    def block(sign,i,j,k):
        if sign == '-':
            C = [[t[i]*H[r][s]+t[i+1]*G[r][s] for s in range(2)] for r in range(2)]
            return mm(C,D[j])
        return mm(mm(mm(D[k],D[i]), H if sign=='Q' else G),D[j])

    def conjugate(X):
        return mm(mm(P1,X),P0)

    def empty(sign):
        return block(sign,0,0,0)
    Q,S,M = map(empty,['Q','S','-'])
    const = (trace(Q,Q,Q)+3*a0*trace(Q,S,S)+b0*trace(S,S,S),trace(M,M,M))
    print('constant',*[float(v.a) for v in const])
    assert const[0].a>F('.317') and const[1].b<F('-.067')
    # A linear term replaces one matrix in the trace.
    X = block('Q',1,0,0)
    Y = block('S',1,0,0)
    def one(X,Y):
        return (trace(X,Q,Q)+a0*(trace(X,S,S)+trace(Y,Q,S)+trace(Y,S,Q))
                + b0*trace(Y,S,S))
    J = one(X,Y)
    assert 6*abs(J)<F('.808')
    assert 3*abs(one(block('Q',0,0,1),block('S',0,0,1)))<F('.032')
    center = 3*a0*trace(Q,Q,S)+3*b0*trace(Q,S,S)+c0*trace(S,S,S)
    assert 6*abs(J)+abs(center)<F('1.034')
    private,shared=[abs(trace(block('-',i,1-i,0),M,M)) for i in (1,0)]
    assert 6*private+3*shared < F('.382')
    assert 3*private+3*shared < F('.346')

    def majorant(x,s,f,sign):
        # Coefficients of the matrices after collecting absolute values.
        C = [[P() for j in range(2)] for i in range(2)]
        def pair(price):
            return [F(1),price+s,price*s]
        slots = pair(x)
        if sign=='-':
            first=slots+[F(0)]
            first=[p+(x*first[i-1] if i else 0) for i,p in enumerate(first)]
            last=[F(1)]
        else:
            first,last=slots,[F(1),f]
        for i,pi in enumerate(first):
            for j,pj in enumerate(slots):
                for k,pk in enumerate(last):
                    B=conjugate(block(sign,i,j,k))
                    for r,l in bits(2):
                        C[r][l]+=P([F(0)]*(i+j+k)+[pi*pj*pk*abs(B[r][l])])
        return C
    E=[0,0]
    for row,spec,weight,targets in zip(rows,small,(1,kappa),('.0103 .0248','2.49 3.31')):
        s,f,*_=numbers(row)
        _,_,J,*_,x=numbers(spec)
        Q,S,M = [majorant(x,s,f,sign) for sign in ('Q','S','-')]
        y=P([0,s])
        costs=[trace(Q,Q,Q)+3*a*y*trace(Q,Q,S)+3*(a+b*y)*trace(Q,S,S)
               +(b+c*y)*trace(S,S,S),trace(M,M,M)]
        higher = [sum(v[2:]) for v in costs]
        print('degree at least two',float(s),*[float(v) for v in higher])
        for i,cap in enumerate(numbers(targets)):
            assert higher[i]<cap
            E[i]+=weight*cap
        E[0]+=weight*(F('.808')*min(x,J)+F('.032')*J+F('1.034')*s)
        E[1]+=weight*(F('.382')*min(x,J)+F('.346')*s)
    lo=(F('.317')-E[0])/(2-d)**13
    hi=(E[1]-F('.067'))/d**9
    print('errors',*[float(v) for v in E])
    print('separation',float(lo),float(hi))
    assert lo > F('.16') and 0 < hi < F('.12')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run with assertions enabled.')
    check_prices()
    surface()
