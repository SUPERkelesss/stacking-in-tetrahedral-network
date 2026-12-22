"""Straight hexagons for the 02 rule. No numerical input or optimization.

An edge carries two bits. Each of the six outgoing strips has width three.
All comparisons use fractions, or integers with a common denominator.
"""
from fractions import Fraction as F
from itertools import combinations_with_replacement, product
from math import lcm
import numpy as np

if not __debug__:
    raise RuntimeError("assertions required")

BITS = list(product(range(2),repeat=3))
SLOTS = range(4)
BOOST = F(503,500)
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


def tail(T):
    words = [v for n in (1,2) for v in combinations_with_replacement(SLOTS,n) if any(v)]
    g = [{w:F(v,1000) for w,v in zip(words,row)} for row in COSTS]
    def price(i,u):
        if not any(u):
            return F(1)
        if len(u)==3:
            return max(M[u] for M in T[i])
        return g[i][tuple(sorted(u))]
    for i in (0,1):
        largest = F(0)
        count = 0
        for u in words:
            opts = [()]+[w for w in words if (len(w),1-i)<(len(u),i)]
            for v in product(opts,repeat=3-len(u)):
                for A in T[i]:
                    z = F(0)
                    for x in product(SLOTS,repeat=len(v)):
                        r = A[u+x]
                        for w,b in zip(v,x):
                            r *= price(1-i,w+(b,))/price(1-i,w)
                        z += r
                    count += 1
                    largest = max(largest,z/price(i,u))
        print('tail','QP'[i],count,'bounds, ratio per mille <=',ceil(largest*1000))
        assert largest<F(999,1000) and count==(312,330)[i]
    return [np.array([price(i,(j,)) for j in SLOTS],dtype=object) for i in (0,1)]


def ceil(z):
    return -(-z.numerator//z.denominator)


def multi(A):
    # Matrices with a leading index for all lists of external labels.
    X = np.eye(A[0].shape[-1],dtype=object)[None]
    for t in A:
        X = (X[:,None]@t[None]).reshape(-1,*X.shape[1:])
    return X


def closed(L):
    x,y = multi(L[:3]),multi(L[3:])
    return (x.reshape(len(x),-1)@y.swapaxes(-1,-2).reshape(len(y),-1).T
            ).reshape((4,)*6)


def pieces(T,i,n):
    # Indices transverse to the path, then predecessor and successor.
    # In the positive comparison, every tensor dominates a missing site.
    types = [i^(j%2) for j in range(n)]
    for labels in product(*(range(len(T[j])) for j in types)):
        for j,(a,b) in enumerate(zip(labels,labels[1:])):
            if (types[j]==0 and BITS[a][2]!=b) or (types[j]==1 and BITS[b][1]!=a):
                break
        else:
            yield tuple(T[i][a] for i,a in zip(types,labels))


def step(T,i,x,y):
    # A single hexagon. Its outer three vertices are attached
    # through the two legs a,b. At (0,0) omit this path.
    h = np.zeros((4,4),dtype=object)
    for A,B,C in pieces(T,i,3):
        l = x[1-i]@A
        m = sum(y[k]*B[k] for k in SLOTS)
        r = C@x[1-i]
        h = np.maximum(h,l@m@r.T)
    h[0,0] = 1
    assert np.array_equal(h,h.T)
    U = np.zeros((4,4,4),dtype=object)
    for A,B,C in pieces(T,1-i,3):
        v = sum(h[a,b]*(A[a]@B@C[b]) for a,b in product(SLOTS,repeat=2))
        U = np.maximum(U,v)
    assert np.array_equal(U,U.swapaxes(1,2))
    return U


def boundary(T,x):
    matrices = []
    for i in (0,1):
        y = x[i]
        # Work inwards from the end of a strip.
        for j in range(2):
            M = step(T,i,x,y)
            nums = [1000]+[ceil(1000*(x[i]@M[k]@x[i])) for k in (1,2,3)]
            y = np.array([F(t,1000) for t in nums])
            targets = (((171,385,313),(124,311,220)),
                       ((86,429,153),(64,364,110)))
            assert tuple(nums[1:]) == targets[i][j]
            print('strip','QP'[i],'next prices per mille',*nums)
        matrices.append(step(T,i,x,y))
    L = np.zeros((4,4,4),dtype=object)
    for A,B in pieces(T,1,2):
        v = A@sum(x[1][u]*B[u] for u in SLOTS)
        L = np.maximum(L,v)
    d = 10**5
    B,C,L = (np.vectorize(ceil,otypes=[object])(m*d) for m in (*matrices,L))
    S = multi([L,B,C])
    return closed([B,C]*3),S,d


def atQ(Q,y,z,w):
    # Put the exterior leg first, then predecessor and successor.
    return Q[digits((y,z,w))].transpose(2,0,1)


def hexagon(U,Q,y,z):
    return [M for j,a in enumerate(y) for M in
            (U[a],atQ(Q,a,y[(j+1)%3],z[j]))]


def deletion(T,W,d):
    # One envelope over all pins. Even at zero indices we can
    # overcharge with the complete trace from the six strips.
    e,(Q,P) = integerize([np.max(t,axis=0) for t in T])
    D = (e*d)**6
    for j in (0,1):
        M = [P,Q]*3
        M[j] = M[j].copy()
        M[j][1:] = 0
        M[j][0,0,0] = 0
        v = F(int((closed(M)*W).sum()),D)
        print('deletion','PQ'[j],'core and ratio upper in millionths',
              ceil(v*10**6),ceil(v*BOOST**5*10**6))
        assert v < F((2592,5357)[j],10**6) and v*BOOST**5 < 1-1/BOOST


def six(R,Q,y,W,d,e):
    low,peak = [],0
    for z in BITS:
        A = -closed(hexagon(R,Q,y,z))
        low.append(int(A.flat[0]))
        A.flat[0] = 0
        peak = max(peak,int((abs(A)*W).sum()))
    h = e**6
    return F(min(low),h),F(peak,h*d**6)


def paths(P,Q,a,b):
    # Eight possible choices of the other top pins on a Q,P,Q path.
    return np.array([multi([atQ(Q,a,i,j),P[i],atQ(Q,i,b,k)])
                     for i,j,k in BITS]).reshape(8,64,16)


def centre(R,Q,y):
    A = Q[digits(y)]
    for j,i in enumerate(y):
        M = R[i].reshape(4,16)
        A = np.moveaxis(np.tensordot(A,M,axes=(j,0)),-1,j)
    return A.reshape((4,)*6).transpose(1,2,3,4,5,0).reshape((16,)*3)


def star(P,R,Q,y,S,d,e):
    # For each path take one midpoint at the all-zero exterior and
    # absolute majorants elsewhere. One multilinear error bound suffices.
    H = centre(R,Q,y)
    A,B,C = [paths(P,Q,y[i],y[(i+1)%3]) for i in range(3)]
    mid = []
    mats = []
    for v in (A,B,C):
        mid.append(v[:,0].max(0)+v[:,0].min(0))  # twice the midpoint
        mats.append((2*abs(v).max(0).T@S.reshape(64,16)).reshape(16,4,4))
    def dot(X,v):
        return int(((X@v[2])@v[1])@v[0])
    x = dot(H,mid)
    w0 = int(np.trace(S[0]@S[0]@S[0]))
    assert w0>=d**9
    U,V,W = mats
    Y = ((U[:,None]@V[None]).reshape(256,16)
         @ W.swapaxes(-1,-2).reshape(16,16).T)
    loss = int((abs(H)*Y.reshape(H.shape)).sum())-w0*dot(abs(H),[abs(v) for v in mid])
    assert loss>=0
    h = 8*e**13
    return F(x,h),F(loss,h*d**9)


def run():
    P,R,Q = local()
    T = upper_tensors(P,Q)
    x = tail(T)
    W,S,d = boundary(T,x)
    deletion(T,W,d)
    e,(P,R,Q) = integerize((P,R,Q))
    print('shape, pins, principal term lower, error upper, margin in millionths')
    for i in range(4):
        y = (0,)*(3-i)+(1,)*i
        for k,(val,err) in [('-',six(R,Q,y,W,d,e)),('+',star(P,R,Q,y,S,d,e))]:
            a,b = val*10**6//1,ceil(err*10**6)
            print(k,i,a,b,a-b,flush=True)
            bounds = {'-': ((44,28),(48,34),(54,42),(56,49)),
                      '+': ((224,92),(195,93),(175,100),(171,115))}
            assert (a,b)==bounds[k][i] and a-b>=7
    print('PASS opposite signs for rule 02')


if __name__=='__main__':
    run()
