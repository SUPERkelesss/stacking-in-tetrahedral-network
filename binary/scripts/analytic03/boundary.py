"""One colour along each unread component for 03.

0 = residual, 1,2,3 = colours, 4 = unread. Each unread component
meets at most one colour. All tests use integer or rational arithmetic.
"""
from functools import lru_cache
from fractions import Fraction as Q
from itertools import product
from pathlib import Path
from math import prod

M = 10**10
EDGE = 2777020000
LOW, HIGH = 513020000, 2405020000
INWARD = (14700000000, M)
X, C, U = S = (0,1,4)
DIR = range(4)
TABLE = {name: int(n) for name, n in (s.split() for s in
         Path(__file__).with_name('boundary.txt').read_text(encoding='ascii').splitlines())}
assert min(TABLE.values()) > 0
PERMS = ((0,1,2,3),(2,3,0,1),(1,0,3,2),(3,2,1,0))


def code(t):
    return ''.join(map(str,t))


@lru_cache(None)
def name(t,c=0):
    def normal(p):
        labels = {X:X,U:U}
        if c:
            labels[c] = C
        return tuple(labels.setdefault(t[i],len(labels)-1) for i in p)
    return code(min(normal(p) for p in PERMS))


def low(t):
    return t[:2]==(X,X) or t[2:]==(X,X)


@lru_cache(None)
def site(x,t,own=0):
    if x==X:
        assert (own and own in t) or (not own and low(t))
        return TABLE[('B' if own else 'R')+name(t,own)]
    if X in t:
        if x==U:
            return TABLE['J'+name(t)]
        if any({t[i],t[i-1]}=={X,U} for i in DIR):
            return TABLE['C'+name(t)]
    return M


def face(i,a,b,c,d):
    if X not in (a,b,c,d) or U not in (a,b,c,d):
        return M
    v,w = sorted((a,c)), sorted((b,d))
    return TABLE['f'+code(v+w if i%2==0 else w+v)]


def boundary():
    # The two factors on an X-U edge come from the two incident faces.
    # Face prices are shared only among U corners adjacent to X.
    def charge(x,i,t):
        a,b = t[i],t[i-3]
        if x==X:
            if U not in (a,b):
                return 1
            other = a if b==U else b
            ids = {C:[0], X:[1,3], U:[2,4]}[other]
            return max(Q(TABLE['ca'[i%2]+str(k)],M) for k in ids)**(2*(a,b).count(U))
        if X not in (a,b):
            return 1
        other = a if b==X else b
        choices = [(C,0),(X,1),(U,2)] if other==X else [(X,3),(U,4)]
        def factor(d,k):
            v = Q(face(i,U,a,d,b),M)**(2 if k<=1 else 1)
            v *= Q(M,TABLE['ac'[i%2]+str(k)])**(2*(a,b).count(X))
            if k==0:
                v *= Q(M,INWARD[i%2])**2
            return v
        return max(factor(d,k) for d,k in choices)
    checks = 0
    for x in (X,U):
        for t in product(S if x==X else (X,U),repeat=4):
            if code(t)!=name(t):
                continue
            if x==X:
                if t.count(C) not in (1,2):
                    continue
                cap = Q(EDGE,M)
                if t.count(C)==2:
                    if t[0]==t[2]:
                        cap = cap**2
                    else:
                        cap = Q(LOW if t[0]==t[1] else HIGH,M)
            else:
                if X not in t:
                    continue
                cap = Q(1)
            val = Q(site(x,t,int(x==X)),M)**2 * prod(charge(x,i,t) for i in DIR)
            assert val<=cap**2, (x,t,float(val/cap**2))
            checks += 1
    assert checks==23
    print('initial comparisons',checks)


def replace(t,i,z):
    return t[:i]+(z,)+t[i+1:]


def holder(values,old,n):
    # Round M times a power mean up. There are at most three entries.
    target = sum((v*M)**n for v in values)
    m = len(values)*old**n
    l,h = -1,1
    while m*h**n<target:
        h *= 2
    while h-l>1:
        k = (l+h)//2
        if m*k**n>=target:
            h = k
        else:
            l = k
    return h


def hull(points):
    # Upper-right convex hull, in order of decreasing first coordinate.
    h = []
    for x,y in sorted(set(points), reverse=True):
        if h and h[-1][1]>=y:
            continue
        while len(h)>1:
            a,b = h[-2]
            c,d = h[-1]
            if (a-c)*(y-d)<(d-b)*(c-x):
                break
            h.pop()
        h.append((x,y))
    return h


def sector(t,i,l,r):
    # The i-th neighbour sees the two diagonals l,r. Account also for
    # the face between i and i+1. The pair is stored at scale M^2.
    a,b = t[i],t[i-3]
    if C not in t and r==C and U in (a,b):
        return []
    phases = (C,) if C in t else (1,2,3)
    others = [U]*4
    others[i-1],others[i-3] = l,r
    j = (i+2)%4
    pairs = []
    for far in S:
        others[i] = far
        if a==U:
            n,k = others.count(X),others.count(C)
            if k and (C not in t or n>t.count(X)):
                continue
        def lifts(h,z):
            if z!=C or a!=X or not (i==h or t[h]==X):
                return (z,)
            return (1,2,3)
        for w in product(*(lifts(h,z) for h,z in enumerate(others))):
            marks = [0]
            if a==X:
                marks = ([0] if low(w) else []) + sorted(set(w)-{X,U})
            for own in marks:
                old = site(a,w,own)
                x = site(a,replace(w,j,X),own)
                y = [site(a,replace(w,j,z),own) for z in phases] if a==X else [site(a,replace(w,j,C))]
                pairs.append((holder([x],old,1),holder(y,old,max(t.count(X),1))))
    if not pairs:
        return []
    base = face(i,U,a,r,b)
    u,v = [holder([face(i,z,a,r,b)],base,1) for z in (X,C)]
    if a!=X:
        pairs = [tuple(map(max,zip(*pairs)))]
    return hull((u*x,v*y) for x,y in pairs)


def walk(t):
    # Matrix product on the three diagonal symbols, with an extra flag
    # marking an X diagonal on a C-U face in the colour-only case.
    h = {(l,l,X in t): [(1,1)] for l in S}
    for i in DIR:
        g = {}
        for l,r in product(S,repeat=2):
            v = sector(t,i,l,r)
            if not v:
                continue
            tag = r==X and {t[i],t[i-3]}=={C,U}
            for (a,b,marked),p in h.items():
                if b==l:
                    out = g.setdefault((a,r,marked or tag),[])
                    out.extend((x*u,y*w) for x,y in p for u,w in v)
        h = {k:hull(p) for k,p in g.items()}
    return hull([v for l in S for v in h.get((l,l,True),())])


def verify():
    assert TABLE['f0411']==TABLE['f1104']==M
    assert all(v>=M for k,v in TABLE.items() if k[0]=='C')
    count = tests = worst = 0
    for t in product(S,repeat=4):
        if code(t)!=name(t) or C not in t and not low(t):
            continue
        if X not in t and U not in t:
            continue
        points = walk(t)
        assert points
        den = site(U,t)
        x = 0 if t.count(C)>=3 else site(X,t,int(C in t))
        y = site(C,t)*(1 if C in t else 3)
        cap = max((a*x+b*y) for a,b in points)
        value = (cap+den*M**7-1)//(den*M**7)
        print('turn',code(t),len(points),value)
        assert value<M,(t,value)
        worst = max(worst,value)
        count += 1
        tests += len(points)
    assert count==22 and tests==107 and worst<=9952300000
    print('words',count,'final hull vertices',tests,'maximum times',M,'at most',worst)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    boundary()
    verify()
