"""Rational checks of the real-stability proof for degree set 12.

The geometric check uses the coefficients of walks of length at most six.
The surface calculation uses two-vertex matrices and the orbits of three
pairs of private neighbours. All roots are bracketed with integers.
"""
from collections import Counter
from fractions import Fraction as F
from itertools import combinations_with_replacement, product
from math import comb, factorial, prod

from check_surface_tables import mat, numbers, mm, trace
from check_signed_layers import I, bits


def upper_root(x,n):
    assert x>=0
    if not x:
        return F(0)
    t=10**12
    lo,hi=0,t
    while lo+1<hi:
        v=(lo+hi)//2
        if v**n*x.denominator>=t**n*x.numerator:
            hi=v
        else:
            lo=v
    assert F(hi,t)**n>=x
    return F(hi,t)


def sqrt(x):
    return upper_root(x,2)


def mul(A,B):
    z=Counter()
    for (x,y),v in A.items():
        for (u,w),t in B.items():
            z[x+u,y+w]+=v*t
    return z


def walks():
    D={(0,0):1,(1,0):1,(0,1):1}
    D1={(-i,-j):1 for i,j in D}
    t=mul(D,D1)
    # Remaining polynomial in t after stripping the mandatory directions.
    for n,polys in [(4,[[3,-6,1],[-8,2],[1]]),
                    (6,[[12,8,-7,1],[34,-23,3],[-13,3],[1]])]:
        for j,poly in enumerate(polys):
            row=Counter()
            for k in reversed(poly):
                row=mul(row,t)
                row[0,0]+=k
            maxima=[]
            for m in range(j//2+1):
                a=row.copy()
                for l in range(j):
                    a=mul(a,D if l>=m else D1)
                if n==4 and j==0:
                    assert all(a[k]==2 for k in t if k!=(0,0))
                if n==4 and j==1:
                    assert all(a[k]==2 for k in D)
                if j==0:
                    del a[0,0]
                maxima.append(max(a.values()))
            print('walks',n,j,maxima)
            assert max(maxima)<= (12 if n==6 else [2,4,3][j])


def tensors():
    def T(i,r):
        return sum(comb(i,j)*comb(4-i,k)*(-1)**(i-j)*prod([r]*(i-j+k))
                   for j in range(i+1) for k in range(5-i) if j+k in (1,2))
    lo, hi = numbers('.7925172139743 .7925172139744')
    assert T(1,lo)>0>T(1,hi)
    r=I(lo,hi)
    t=[I(1),I(0)]+[T(i,r)/T(0,r) for i in range(2,5)]
    assert t[2].b<0 and t[3].a>0 and t[4].a>0
    return t


S,C,h,D,L,H,Q = numbers('.0063 .249 .265 .9998 .0053 .0228 .0103')
t=tensors()


def induction():
    a,b,c=numbers('.246066 .087268 .256168')
    assert all(abs(x)<y for x,y in zip(t[2:],(a,b,c)))
    J=12*h**6/(1-9*h*h)
    assert C*(2*h**4+J)<L
    assert C*h*h+L<H
    assert h*(H+2*C*(4*h**4+J))<Q
    K=2*L*sqrt(L)+3*S*L+S**3
    assert S*S<L
    assert 1-3*a*S*S-b*K>D
    assert 1+3*a*(L+S*S)+b*K<F('1.005')
    assert (a+2*b*S+c*(L+S*S))/D+S*S<C
    assert (3*a*S+3*b*(L+S*S)+c*K)/D<S
    A=a+2*(b+S*a)*S+(c+S*b)*S*S
    B=b+S*a+(c+S*b)*S
    assert A+2*B*sqrt(L)+3*(c+S*b)*L < D*h


def bound(n,r,z):
    # r close same-part pairs and z opposite-part pairs.
    if not n:return F(1)
    if n==1:return F(0)
    f=comb(n,2)-r-z
    assert f>=0
    if n==3:
        return 2*sqrt(H**r*Q**z*L**f)
    return sqrt((2*(r*H+z*Q+f*L)/n)**n)


def lower_degrees(sign):
    if sign==1:
        ind=[(i+j,i//2,i*j) for i in range(7) for j in range(2)]
    else:
        ind=[(i+j+k,comb(k,2),i*(j+k)) for i,j,k in product(range(4),repeat=3)]
    f=[max(bound(n,r,z) for n,r,z in ind if n==k)
       for k in range(8 if sign==1 else 10)]
    return [sum(comb(n,j)*f[j]*S**(n-j) for j in range(n)) for n in range(len(f))]


def positive():
    extra=lower_degrees(1)
    terms=Counter()
    for h0 in combinations_with_replacement(range(3),3):
        w=6*2**h0.count(1)//prod(factorial(h0.count(i)) for i in range(3))
        m=sum(h0)
        avg=F(sum(h0[i]*h0[j] for i in range(3) for j in range(i)),4)
        for e in (0,1):
            n=m+e
            v=sum(t[e+sum(z)]*prod(t[1+i+j]/t[2] for i,j in zip(h0,z)) for z in bits(3))
            if n==0:
                assert v.a>F('.08726')
                continue
            if m in (2,3):
                base=(1-avg)*bound(n,0,m*e)+avg*bound(n,1,m*e)
            else:
                base=bound(n,m//2,m*e)
            terms[n]+=w*abs(v)*(extra[n]+base)
    return terms


def negative():
    extra=lower_degrees(-1)
    a,b,c=t[2:]
    H0=mat(I(0),I(1),b/a)
    H1=mat(I(1),b/a,c/a)
    D0=[mat(t[i],t[i+1],t[i+2]) for i in range(3)]
    W={(i,j,k):mm(H1 if i else H0,D0[j+k]) for i,j,k in bits(3)}
    coeff=Counter()
    # One polynomial matrix cubed, retaining the signs at degrees 0,1,2.
    for X,Y,Z in product(W,repeat=3):
        e=tuple(map(sum,zip(X,Y,Z)))
        n=sum(e)
        if n<=2:
            r=trace(W[X],W[Y],W[Z])
            if n==0:
                assert r.b<F('-.06375')
                continue
            coeff[e]+=abs(r)
        else:
            coeff[e]+=trace(*[[[abs(x) for x in row] for row in W[q]] for q in (X,Y,Z)])
    caps={(1,0,0):'.876',(0,1,0):'.398',(0,0,1):'.398',
          (2,0,0):'.667',(1,1,0):'.384',(1,0,1):'.384',
          (0,1,1):'.186',(0,2,0):'.082',(0,0,2):'.082'}
    for e,x in caps.items():
        assert coeff[e]<F(x)
        coeff[e]=F(x)
    terms=Counter()
    for (i,j,k),x in coeff.items():
        n=i+j+k
        terms[n]+=x*(extra[n]+bound(n,comb(k,2),i*(j+k)))
    return terms


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Run with assertions enabled.')
    walks()
    induction()
    for sign,bounds in [('+',positive()),('-',negative())]:
        print(sign,'errors',*[round(float(bounds[j]),8) for j in sorted(bounds)])
        print(sign,'sum',float(sum(bounds.values())))
        caps = numbers('.01209 .02191 .02763 .01137 .00171 .00016 .00002') if sign=='+' else numbers('.01054 .01481 .02490 .00752 .00332 .00031 .00009 .000002 .000001')
        assert all(bounds[i+1]<v for i,v in enumerate(caps))
        assert len(caps)==max(bounds)
        assert sum(caps)< (F('.075') if sign=='+' else F('.062'))
