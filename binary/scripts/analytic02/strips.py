"""Paired sides and short matrix products for the 02 rule.

An edge carries two bits. Each of the six outgoing strips has width three.
All comparisons use fractions, or integers with a common denominator.
"""
from fractions import Fraction as F
from itertools import combinations_with_replacement, product
from math import lcm, isqrt
import numpy as np

if not __debug__:
    raise RuntimeError("assertions required")

BITS = list(product(range(2),repeat=3))
SLOTS = range(4)
BOOST = F(251,250)
# 0 is Q, 1 is P. The first three prices are for one severed leg.
COSTS = [[555,688,849,152,235,117,548,184,405,666,324,878],
         [257,597,434,88,272,54,179,34,120,569,101,340]]


def digits(y):
    i,j,k = y
    return 4*i+2*j+k


def local():
    t = [F(1),F(0),F(-2,27),F(-4,27),F(32,81)]
    P,R = [np.empty((2,4,4,4),dtype=object) for _ in range(2)]
    Q = np.empty((8,4,4,4),dtype=object)
    E,s,b,c = [],[],[],[]
    for pin,z in enumerate([F(-1),F(3,2)]):
        w = [t[j]+z*t[j+1] for j in SLOTS]
        a = w[1]
        E.append([F(1),F(0),w[2]-a*a,w[3]-3*a*w[2]+2*a**3])
        s.append(F(3,2)*a)
        g = F(19,20) if pin else F(1)
        b.append((1,1,g,F(3,2)))
        c.append((1,F(3,2),F(3,2)/g,F(3,2)))
    for v in product(SLOTS,repeat=3):
        h = tuple(i//2 for i in v)
        L,H = sum(v)-2*sum(h),sum(h)
        for j in (0,1):
            m = E[j][H]*b[j][v[0]]*b[j][v[1]]*b[j][v[2]]
            P[j][v] = t[L]*m
            R[j][v] = t[L+1]*m
        for y in BITS:
            def arm(i,h):
                # Empty incoming upper indices are multiplied by (1,s_y).
                z = F(0)
                for k in BITS:
                    if any(a<b for a,b in zip(k,h)):
                        continue
                    a = t[sum(k)+i]
                    for u in range(3):
                        if k[u]>h[u]:
                            a *= s[y[u]]
                    z += a
                return z
            a0 = arm(0,(0,0,0))
            assert a0>0
            m = (t[L]*arm(0,h)+F(3,2)*t[L+1]*arm(1,h))/a0
            for k in range(3):
                m *= c[y[k]][v[k]]
            Q[digits(y)][v] = m
    assert all(t.flat[0]==1 for t in (*P,*Q))
    return P,R,Q


def integerize(tensors):
    d = lcm(*(a.denominator for t in tensors for a in t.flat))
    def exact(x):
        assert d%x.denominator==0
        return x.numerator*(d//x.denominator)
    return d,[np.vectorize(exact,otypes=[object])(t) for t in tensors]


def upper_tensors(P,Q):
    ans = []
    for t in (Q,P):
        u = abs(t)*BOOST
        u[:,0,0,0] = F(1)
        ans.append(u)
    return ans



def ceil(z):
    return -(-z.numerator//z.denominator)


def root_ceil(z):
    n = isqrt(ceil(z)-1)+1 if z else 0
    assert not z or (n-1)**2 < z <= n*n
    return n


PAIRS = [p for p in combinations_with_replacement(SLOTS,2) if any(p)]
WORDS = [(1,),(2,),(3,)]+PAIRS


def tail(T):
    prices = [{w:F(v,1000) for w,v in zip(WORDS,row)} for row in COSTS]
    def g(i,u):
        if not any(u):
            return F(1)
        if len(u)==3:
            return max(M[u] for M in T[i])
        return prices[i][tuple(sorted(u))]

    def rows(i,words):
        return np.array([[g(i,u+(a,))/g(i,u) for a in SLOTS] for u in words])
    O = [()]+WORDS[:3]
    X = rows(1,O)
    Y = rows(0,O)
    U = rows(0,[()]+WORDS)
    Q,P = T
    q = (X[0]@Q[:,1:]@X[0]).max(0)
    p = (Y@P[:,1:]@Y.T).max((0,2,3))
    q = [*q]+[np.max(X@Q[:,a,b,:].T) for a,b in PAIRS]
    p = [*p]+[np.max(U@P[:,a,b,:].T) for a,b in PAIRS]
    for i,L in enumerate((q,p)):
        print('tail','QP'[i],*[ceil(t*10000) for t in L])
        assert all(t<g(i,w) for w,t in zip(WORDS,L))
        assert scaled(L,10000) == (
            (4163,6856,6888,1451,2267,1145,5460,1808,4035,6636,3226,8747),
            (2561,5947,4026,876,2708,535,1775,339,1194,5667,1004,3384))[i]
    return np.array([Y[0],X[0]])


def up(A,d):
    return np.vectorize(ceil,otypes=[object])(d*A)


def qfam(T,*labels):
    return np.maximum.reduce([T[0][j] for j,c in enumerate(BITS)
           if all(v is None or v==k for v,k in zip(labels,c))])


def pairs(T):
    for a in (0,1):
        for b,c in product(range(2), repeat=2):
            yield T[1][a], T[0][digits((b,a,c))]


def triples(T,i):
    # Types i,j,i. Keep P pins. Majorize Q only over spare pins.
    if i:
        for a,b in product(range(2), repeat=2):
            yield T[1][a],qfam(T,None,a,b),T[1][b]
    else:
        for a in (0,1):
            yield qfam(T,None,None,a),T[1][a],qfam(T,None,a,None)


def sides(T,x,d):
    W = []
    for i in (0,1):
        j = 1-i
        R = np.zeros((4,4),dtype=object)
        for P,Q in pairs(T):
            A,B = (P,Q) if i==0 else (Q.swapaxes(1,2),P)
            for a,b in product(SLOTS,repeat=2):
                v = A[a]@B[b]@x[j]
                R[a,b] = max(R[a,b],x[i]@v)
                R[a,b] = max(R[a,b],F(root_ceil(d*d*(v@v)),d))
        R[0,0] = F(1)
        W.append(up(R,d))
    e = np.zeros(4,dtype=object)
    for P,Q in pairs(T):
        for a in SLOTS:
            A = P[a]@sum(x[1][b]*Q[b] for b in SLOTS)
            v = np.array([sum((A*A).flat),sum((x[0]@A)**2),sum((A@x[1])**2),
                          (x[0]@A@x[1])**2])
            e[a] = max(e[a],root_ceil(d*d*v.max()))
    e[0] = d
    return W,e


def boundary(T,x,d=10**5,f=10**4,n=3,pr=False):
    W,e = sides(T,x,f)
    if pr:
        print('side prices (ten-thousandths)',*W,e,sep='\n')
    D,T = integerize(T)
    matrices = []
    for i in (0,1):
        j = 1-i
        Z = np.array([v*np.outer(x[j],x[j]) for v in x[i]])
        Z = up(Z,10**9)
        z = 10**9
        for k in range(n):
            # Outer triple H(a,b) = <Z(t), A(a) B(t) C(b)> summed in t.
            H = np.zeros((4,4),dtype=object)
            for A,B,C in triples(T,i):
                h = sum(sum(A[:,l,:]@B[t]@C[:,:,r].T*Z[t,l,r]
                            for l,r in product(SLOTS,repeat=2)) for t in SLOTS)
                H = np.maximum(H,h)
            H = up(H*F(1,z*D**3),d)
            H[0,0] = d
            assert np.array_equal(H,H.T)
            # Inner triple F(t) = sum H(a,b) A(a) B(t) C(b).
            B0 = np.zeros((4,4,4),dtype=object)
            for A,B,C in triples(T,j):
                b = sum(H[a,c]*(A[a]@B@C[c]) for a,c in product(SLOTS,repeat=2))
                B0 = np.maximum(B0,b)
            M = up(B0*F(1,d*D**3),d)
            assert np.array_equal(M,M.swapaxes(1,2))
            if pr:
                print('H','QP'[i],k,*H[np.triu_indices(4)])
            Z = W[i]@M@W[i].T
            z = d*f*f
        matrices.append(M)
    L = np.maximum.reduce([A@sum(e[a]*B[a] for a in SLOTS) for A,B in pairs(T)])
    matrices.append(up(L*F(1,f*D**2),d))
    if pr:
        for i,M in enumerate(matrices):
            for j,m in enumerate(M):
                print('BCL'[i],j,*(m[np.triu_indices(4)] if i<2 else m.flat))
    return matrices,d


def chain(ms):
    z = ms[0]
    for m in ms[1:]:
        z = z@m
    return z


def ring(ms):
    return int(np.trace(chain(ms)))


def lift(T,B):
    return sum(np.kron(t,b) for t,b in zip(T,B))


def compress(matrices,d,f=10000):
    """One vacuum block and one active block, HS norms rounded up."""
    parts = [slice(1),slice(1,4)]
    blocks = []
    expected = ((10045,549,549,344,80,205,205,185,477,768,768,720,183,276,276,329),
                (10118,702,702,459,24,190,190,224,390,1035,1035,754,39,180,180,442),
                (10237,2079,488,2053,52,387,876,1352,483,1974,3337,3967,48,412,807,3056))
    for B in matrices:
        N = np.empty((4,2,2),dtype=object)
        for a,b in product(range(2),repeat=2):
            for k in SLOTS:
                X = B[k,parts[a],parts[b]]
                N[k,a,b] = root_ceil(F(f*f*int(np.sum(X*X)),d*d))
        assert tuple(N.flat)==expected[len(blocks)]
        blocks.append(N)
    print('compressed (ten-thousandths)')
    for tag,B in zip('BCL',blocks):
        print(tag,*[tuple(t.flat) for t in B])
    return blocks,f


def scaled(u,scale=10**6):
    return tuple(ceil(t*scale) for t in u)


def hexagon(P,Q,B,C,d,e):
    """One uninflated absolute hexagon covers both deletions and the denominator."""
    A,U = abs(P).max(0),abs(Q).max(0)
    val = ring([lift(A,B),lift(U,C)]*3)
    vac = ring([A[0],U[0]]*3)
    price = ring([B[0],C[0]]*3)
    diff = F(val-vac*price,(d*e)**6) + F(vac,e**6)-1
    print('ordinary hexagon (millionths)',*scaled([F(vac,e**6),diff]))
    assert scaled([F(vac,e**6),diff]) == (1001267,19036)
    assert diff<F(20,1000)
    for j in (0,1):
        H = [A,U]*3
        H[j] = H[j].copy()
        H[j][1:] = 0
        H[j][0,0,0] = 0
        w = ring([lift(t,m) for t,m in zip(H,[B,C]*3)])
        v = F(w,(e*d)**6)
        print('deletion','PQ'[j],*scaled([v,v*BOOST**5]))
        assert ceil(v*10**6) == (1608,3552)[j]
        assert v*BOOST**5<1-1/BOOST
    assert F(102,100)*BOOST**7<F(105,100)
    return F(price,d**6)


def pair(R,Q,B,C,a,b):
    options,vac = [],[]
    for z in (0,1):
        V = Q[digits((z,a,b))]
        vac.append(R[a,0]@V[0])
        options.append(sum(np.kron(abs(R[a,k]@V[l]),B[k]@C[l])
                           for k,l in product(SLOTS,repeat=2)))
    return vac,np.maximum.reduce(options)


def path(P,Q,L,B,C,a,b):
    options = []
    for z in (0,1):
        U = qfam([abs(Q)],None,a,z)
        Y = qfam([abs(Q)],None,z,b)
        options.append(lift(U,L)@lift(abs(P[z]),B)@lift(Y,C))
    return np.maximum.reduce(options)


def centre(Z,U,V,W):
    ans = 0
    for i,j in product(SLOTS,repeat=2):
        T = U[i]@V[j]
        ans += np.sum(T*sum(Z[i,j,k]*W[k] for k in SLOTS).T)
    return int(ans)


def show(P,R,Q,M,d):
    e,(P,R,Q) = integerize([P,R,Q])
    B,C,L = M
    w = hexagon(P,Q,B,C,d,e)
    v = F(ring([L[0],B[0],C[0]]*3),d**9)
    print('zero cut prices (*1e6, down)',*[x*10**6//1 for x in (w,v)])
    assert (w*10**6//1,v*10**6//1) == (1074880,1193947)
    pairs0 = {(a,b):pair(R,Q,B,C,a,b) for a,b in product(range(2),repeat=2)}
    paths = {(a,b):path(P,Q,L,B,C,a,b) for a,b in product(range(2),repeat=2)}
    print('j, one face correction and full trace,')
    print('three faces principal, correction and full trace (*1e8)')
    for j in range(4):
        y = (0,)*(3-j)+(1,)*j
        ab = list(zip(y,y[1:]+y[:1]))
        def corr(zz):
            U = [pairs0[k][0][z] for k,z in zip(ab,zz)]
            return w*ring([abs(t) for t in U])-ring(U)
        m = min(map(corr,BITS))/e**6
        h = F(ring([pairs0[k][1] for k in ab]),(d*e)**6)
        Z = Q[digits(y)]
        assert R[0,1,0,0]==R[1,1,0,0]
        A = F(Z[1,1,1]*R[0,1,0,0]**3,e**4)
        assert A>0
        D = (1+v)*A
        T = [np.kron(abs(R[a]),np.eye(2,dtype=object))@paths[a,b] for a,b in ab]
        b = F(centre(abs(Z),*T),e**13*d**9)
        row = (m*10**8//1,ceil(h*10**8),A*10**8//1,D*10**8//1,ceil(b*10**8))
        print(j,*row)
        assert row == ((12002,13857,22738,49886,37210),
                       (13705,15981,20425,44811,35665),
                       (15214,17902,18773,41188,35136),
                       (16475,19674,18453,40485,36317))[j]
        U,H,A,D,B0 = row
        assert H-U<3600*F(98,100) and D-B0>3600*F(105,100)


def main():
    P,R,Q = local()
    T = upper_tensors(P,Q)
    x = tail(T)
    M,d = boundary(T,x,pr=True)
    N,f = compress(M,d)
    show(P,R,Q,N,f)
    print('PASS separated three-point functions for rule 02')


if __name__=='__main__':
    main()
