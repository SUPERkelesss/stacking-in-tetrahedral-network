"""Hand arithmetic for the layer estimate in paper/analytic/shell.tex.

All quantities are rationals. The two matrix evaluations collect like
terms only after taking a positive majorant. No search is used.
"""
from fractions import Fraction as F
from math import comb


def numbers(seq):
    return tuple(map(F, seq.split()))


d = F('.996')
cases = {
    '023': (
        '1.1451026911 1.1451026913 .12957 .12958 .22630 .22631 .33661 .047',
        '10900 4300 1595 854 2017 846 473 7 19',
        '13700 6400 4121 2049 4189 1733 3258 1990 1618'),
    '012': (
        '.68469473 .68469474 .1395 .1396 .0344 .0345 .267 .048',
        '1060 290 111 76 146 111 32 1 1 49 88 116 146',
        '1100 430 180 122 193 138 125 96 43 81 119 150 193'),
    '0124': (
        '.744644285 .744644286 .0610 .0611 .0909 .091 .392 .010',
        '1030 230 48 30 77 48 7 1 1 10 35 52 78',
        '1080 460 164 76 211 75 69 37 9 40 73 106 164'),
    '013': (
        '.7244919590 .7244919591 .09685 .09686 .06351 .06352 .76463 .022',
        '1050 230 70 47 105 70 14 1 1 22 55 77 123',
        '1200 590 289 108 344 122 151 71 28 119 167 221 388')
}

class P(tuple):
    def __new__(cls,v=0):
        return tuple.__new__(cls,[F(v)] if isinstance(v,(F,int)) else v)

    def __add__(self,q):
        q=P(q)
        r=[F()]*max(len(self),len(q))
        for p in [self,q]:
            for i,x in enumerate(p):
                r[i]+=x
        return P(r)

    __radd__=__add__

    def __mul__(self,q):
        q=P(q)
        r=[F()]*(len(self)+len(q)-1)
        for i,x in enumerate(self):
            for j,y in enumerate(q):
                r[i+j]+=x*y
        return P(r)

    __rmul__=__mul__

def mm(a,b):
    return [[sum(a[i][k]*b[k][j] for k in range(2)) for j in range(2)] for i in range(2)]

def trace(a,b,c):
    z=mm(mm(a,b),c)
    return z[0][0]+z[1][1]

def mat(a,b,c):
    return [[a,b],[b,c]]

def receiver(k, row, U, V):
    # Coefficients of (U+V x^2)^k - (sum binom(k,i) g_ki x^i)^2.
    q = P([comb(k,j)*z for j,z in enumerate(row)])
    t = P(1)
    for _ in range(k):
        t *= P([U,0,V])
    t += (-1)*(q*q)
    # Symmetric tridiagonal Gram matrix on 1,x,...,x^k.
    a,b = 1,t[0]
    assert b>0
    for j in range(1,k+1):
        a,b=b,t[2*j]*b-(t[2*j-1]/2)**2*a
        assert b>0, (k,row,j,b)


def small023(a,b,c,R,U,V,f,q,l,x,H,I,O,A,B,C):
    # Set the norm for receivers touched by exactly two senders.
    u,v=(U,V) if R else (F('1.15'), F('.251'))
    receiver(2,[1,q,l],u,v)
    T=F('.422') if R else F('.258')
    for i in range(4):
        for j in range(4-i):
            k=3-i-j
            # i private, j double, k triple.
            w=[0,a,b,c]
            val=F()
            for s in range(j+1):
                for t in range(k+1):
                    m=sum(comb(i,h)*f**h*w[h+s+t] for h in range(i+1))
                    val+=comb(j,s)*comb(k,t)*u**(j-s)*v**s*U**(k-t)*V**t*m*m
            disc=F('.915')**(2*i) if R else F('.8')**(2*i+j)
            assert val<=(d*T)**2*disc,(i,j,val,disc)
    end4=T**4 * (F('.915')**3 if R else F('.8')**6)
    g=mat(1,q,l)
    def dot(b,m):
        return sum(b[i]*b[j]*m[i][j] for i in range(2) for j in range(2))
    def h(t):
        return (2*a*t+b*t*t,a+2*b*t+c*t*t)
    def lone(t):
        return (3*a*t+3*b*t*t+c*t**3)/d
    # Two roots. Include the common receiver in the adjacency estimate.
    adj=dot(h((f+H)/2),mat(1,A+B*f,B+C*f))/d**2
    diff=lone((2*f+H)/3)**2
    bound2=F('.078') if R else F('.0066')
    assert max(adj,diff)<bound2
    # Three roots. The distinct common receivers form a simple graph on the roots.
    h0,h1=h(f)
    star=(h0**3+3*A*h0**2*h1+3*B*h0*h1**2+C*h1**3)/d**3
    s=mat(a*f,a+b*f,b+c*f)
    z=mm(s,g)
    empty=lone(f)**3
    edge=lone(f)*dot(h(f),g)/d**2
    path=dot(h(f),mm(mm(g,s),g))/d**3
    cycle=trace(z,z,z)/d**3
    bound3=F('.040') if R else F('.0031')
    assert max(star,empty,edge,path,cycle)<bound3
    # Exterior marked horizontal positions. Shared neighbours join chains of length at most two.
    m=(a*f,a+b*f)
    assert 2*a*f+b*f*f<=d*x
    assert dot(m,g)<=(d*x)**2
    assert dot(m,mm(mm(g,mat(0,a,b)),g))<=(d*x)**3
    print('023',str(R),'pair and triple terms',
          *[float(y) for y in (adj,diff,star,empty,edge,path,cycle,end4)])
    return O,bound2,bound3,end4


def audit(name,data):
    lo,hi,al,a,bl,b,c,kappa=numbers(data[0])
    r=F('.48') if name=='023' else F('.45')
    s2,s3,s4={'023':(-1,-1,1),'012':(-1,-1,1),'0124':(-1,1,1),'013':(1,1,-1)}[name]
    # Terms of (1+rX)^(4-i) (X-r)^i at allowed degrees.
    def T(i,positive,negative):
        return sum(comb(i,j)*comb(4-i,k)*(-1)**(i-j)
                   *(negative if (i-j)%2 else positive)**(i-j+k)
                   for j in range(i+1) for k in range(5-i) if str(j+k) in name)
    assert T(1,lo,lo)>0>T(1,hi,hi)
    for i,sgn,L,H in [(2,s2,al,a),(3,s3,bl,b),(4,s4,0,c)]:
        aa,bb=sorted([sgn*T(i,lo,hi),sgn*T(i,hi,lo)])
        assert L*T(0,hi,hi)<aa<=bb<H*T(0,lo,lo)

    # Use coefficientwise positive majorants. The exact leading terms
    # are extracted separately before normalizing by the unmarked sum.
    u,v=b/al,c/al
    def poly(z,y,e,w,l):
        t=P([0,1])
        z,y,e,w,l=(t*i for i in [z,y,e,w,l])
        def F(x,y):
            return mat(1+a*x*y,a*(x+y)+b*x*y,a+b*(x+y)+c*x*y)
        M=mm(mm(F(z,y),mat(1,a*l,a+b*l)),F(z,y))
        R=mm(mat(0,1,u),M)
        S=mm(mat(1,u,v),M)
        pos=(trace(R,R,R)+3*a*e*trace(R,R,S)
             +3*(a+b*e)*trace(R,S,S)+(b+c*e)*trace(S,S,S))
        t0=1+a*(z*z+2*z*w)+b*w*z*z
        t1=a*(2*z+w)+b*(z*z+2*z*w)+c*z*z*w
        N=mm(mat(t1,t0+u*t1,u*t0+v*t1),F(z,w))
        return pos,trace(N,N,N)
    err = [[],[]]
    tests=[]
    loss=[F(),F()]
    for R, price, table in ((F(0),F(1),data[1]),(r,kappa,data[2])):
        U,V,f,q,l,x,H,I,O,*tseq=[v/(10000 if name=='023' else 1000) for v in numbers(table)]
        A=a*R/d
        B=(a+b*R)/d
        C=(b+c*R)/d
        assert A*A*U*U+2*B*B*U*V+C*C*V*V <= f*f
        assert U*A*A+V*B*B <= q*q
        assert U*B*B+V*C*C <= l*l
        if name!='023':assert 2*a*a*U*V+b*b*V*V <= (d*x)**2
        for j,row in enumerate([(1,f),(1,q,l),(1,A,B,C)],1):
            receiver(j,row,U,V)
        assert A+2*B*f+C*f*f<=H
        assert 2*B<1 and A+C*H**2<=(1-2*B)*I
        assert 3*a*I+3*b*H**2+c*H**3<=d*O
        if name=='023':
            tests.append(small023(a,b,c,R,U,V,f,q,l,x,H,I,O,A,B,C))
        else:
            t0,t1,t2,t3=tseq
            assert t0<=t1<=t2<=t3<=r
            for j,t in enumerate((t0,t1,t2,t3)):
                w=[0,a,b,c]
                S=sum(comb(j,i)*U**(j-i)*V**i * sum(
                    comb(3-j,m)*w[m+i]*f**m for m in range(4-j))**2 for i in range(j+1))
                assert S<=(d*t)**2
            tests.append((O,t1*t1,t2**3,t3**4))
        # Two or three horizontal slots, or a vertical slot and at most two horizontal.
        loss[0]+=price*(3*a*H**2+b*H**3)
        loss[1]+=price*(a*(H**2+2*R*I)+b*R*H**2)
        for idx,(L,J) in enumerate(zip(poly(x,R,R,R,f),poly(I,R,R,R,I))):
            if R==0:
                err[idx].append(L[0]-(b if idx==0 else b**3+3*a*b))
            err[idx].append(price*(J[1]+sum(L[2:])))
    for j,(p,q) in enumerate(zip(*tests),1):
        assert p+kappa*q<=kappa*r**j
    assert max(loss)<1-d
    print(name,'denominator deviations',*(float(y) for y in loss))
    for label,e in zip(('star','hexagon'),err):
        assert min(e)>=0
        print(label,*(float(x) for x in e+[sum(e)]))
    left=(bl-sum(err[0]))/(2-d)**13
    lead=b**3+(3*a*b if s2>0 else -3*al*bl)
    right=max(0,lead+sum(err[1]))/d**9
    print('separation',float(left),'>',float(right))
    assert left>right


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Run with assertions enabled.')
    for key,spec in cases.items():
        audit(key,spec)
