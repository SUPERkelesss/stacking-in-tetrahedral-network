"""Exact arithmetic audit for paper/analytic/paired.tex.

A path through the remaining honeycomb is bounded on paper. The largest
finite sum here cuts five internal edges of the displayed 19-site patch.
"""
from fractions import Fraction as F
from functools import lru_cache
from math import comb, prod
from itertools import combinations, product
from collections import Counter
from check_surface_tables import mat, mm, numbers, receiver


D = ((0,0),(1,0),(0,1))
T = ((0,0),(1,0),(1,-1),(-1,0))
data = {
    '0134': (
        '1/5 -3/5 .997 .4 .070',
        '1.12 .33 .173 .116 .213 .070 0 1.20 .282 .252 .766 .985 .110',
        '1.17 .521 .272 .169 .279 .208 .152 1.28 .384 .371 .781 .944 .136'),
    '123': (
        '-1/7 -1/7 .999 .23 .075',
        '1.16 .24 .107 .071 .155 .031 0 1.23 .188 .142 .766 .984 .063',
        '1.14 .29 .123 .085 .154 .069 .047 1.23 .210 .154 .771 .979 .065'),
}


def row(table,s,a,c,d):
    U,V,f,q,l,H,I,u,v,t,la,mu,x=numbers(table)
    A=a*s/d
    B=a/d
    C=c*s/d
    assert A*A*U*U+2*B*B*U*V+C*C*V*V<=f*f
    assert U*A*A+V*B*B<=q*q and U*B*B+V*C*C<=l*l
    for h,g in enumerate([(1,f),(1,q,l),(1,A,B,C)],1):
        receiver(h,g,U,V)
    receiver(2,[1,q,l],u,v)
    assert A+2*B*f+C*f*f<=H
    assert 2*B<1 and A+C*H**2<=(1-2*B)*I
    for i in range(4):
        for j in range(4-i):
            k=3-i-j
            w=[0,a,0,c]
            val=F()
            for n in range(j+1):
                for m in range(k+1):
                    z=sum(comb(i,h)*f**h*w[h+n+m] for h in range(i+1))
                    val+=comb(j,n)*comb(k,m)*u**(j-n)*v**n*U**(k-m)*V**m*z*z
            assert val<=(d*t*la**i*mu**j)**2,(s,i,j,val,(d*t*la**i*mu**j)**2)
    assert 0<la<mu**4<1
    # The boundary X sites form paths of at most four vertices.
    G=mat(1,q,l)
    z=[[f,0],[1,0]]
    assert 2*a*f<=d*x
    for n in (2,3,4):
        z=mm(G,z)
        assert a**n*(f*z[0][0]+z[1][0]) <= (d*x)**n, (s,x,n)
        z=z[::-1]
    # Two adjacent roots and two nonadjacent roots.
    z=(H+f)/2
    v0,v1=2*a*z,a+c*z*z
    adj=(v0*v0+2*v0*v1*(A+B*f)+v1*v1*(B+C*f))/d**2
    z=(H+2*f)/3
    far=((3*a*z+c*z**3)/d)**2
    # The path of length two in the adjacent case was included at price (a/d)^3.
    return (t,la,mu),(x,s,f),(H,I,adj,far)


def bounds(tag):
    alpha,gamma,d,r,k=numbers(data[tag][0])
    a,c=abs(alpha),abs(gamma)
    p,b=a/d,c/d
    w,x0,_=row(data[tag][1],0,a,c,d)
    z,x1,(H,I,adj,far)=row(data[tag][2],r,a,c,d)
    for base in (w,z):
        assert base[0]<r
    # For four roots there are at least four private sites, otherwise at least three.
    for n,h in [(4,4),(6,3)]:
        u,v=[t**n*la**h*mu**(2*(12-2*h)) for t,la,mu in (w,z)]
        assert u+k*v<k*r**n, (tag,n,u+k*v,k*r**n)
    # An odd group in an even test has an additional mark elsewhere.
    K4=p**5*(2+32*p**2/(1-4*p*p))
    K3=p**4*(2+16*p**2/(1-4*p*p))
    K2=K4+p**3
    tau=p*p+2*p*b*K4+b*b*(K4*K4+2*K2*K2)
    near=(p+K2+7*K4)*tau+k*adj
    distant=(2*K2+7*K4)*tau+k*far
    assert max(near,distant)<k*r*r
    assert max(3*a*(K4+k*H**2),a*(K4+k*(H**2+2*r*I)))<=1-d
    u=x1[0]
    f=x1[2]
    adjerr=near-a**3
    # Error of the leading coefficient when all three exact denominators are largest.
    assert (a**3-(a/(2-d))**3) <= (p**3-a**3)
    prices={
        'xx':K4+k*u*u+p**3-a**3, 'll':K4+k*f*f+p**3-a**3,
        'yy':max(distant,adjerr), 'lx':K3+k*u*f,
        'xy':2*p*k*r*I, 'ly':k*r*I,
    }
    print(tag,'prices',*(f'{key} {float(cost):.8f}' for key,cost in prices.items()))
    print('K4, K3, near, far',*[float(v) for v in [K4,K3,near,distant]])
    return x0,x1,prices


def add(p,v):
    return (p[0]+v[0],p[1]+v[1])


def sub(p,v):
    return (p[0]-v[0],p[1]-v[1])


class Region:
    def __init__(self,sign):
        marked={(sign*x,sign*y) for x,y in T}
        V={sub(p,v) for p in marked for v in D}
        counts=Counter(add(z,v) for z in V for v in D)
        U=marked|{x for x in counts if counts[x]>1}
        def exits():
            X=Counter(add(p,v) for p in V for v in D if add(p,v) not in U)
            L=Counter(sub(p,v) for p in U for v in D if sub(p,v) not in V)
            assert max(X.values())==max(L.values())==1
            common=[(q,add(q,v)) for q in L for v in D if add(q,v) in X]
            return X,L,common
        _,_,[(q,p)]=exits()
        U.add(p)
        V.add(q)
        X,L,common=exits()
        assert not common and (len(U),len(V),len(X),len(L))==(
            (6,9,10,1) if sign==1 else (9,10,7,4))
        # Every exterior incidence has its own variable. Determine shared neighbours directly.
        xslots=[('x',p) for p in X]
        self.marks={(0,p) for p in marked}
        self.sites=sorted([(0,p) for p in U]+[(1,p) for p in V])
        self.exterior={p:[] for p in self.sites}
        self.edges=[]
        for q in V:
            self.exterior[1,q].append(('y',q))
            for v in D:
                p=add(q,v)
                if p in U:
                    self.edges.append(((0,p),(1,q)))
                else:
                    self.exterior[1,q].append(('x',p))
        for p in U:
            for v in D:
                if sub(p,v) not in V:
                    self.exterior[0,p].append(('l',sub(p,v)))
        self.slots=sorted(z for x in self.sites for z in self.exterior[x])
        assert len(set(self.slots))==len(self.slots)
        nbr={('x',p):{sub(p,v) for v in D}-V for p in X}
        nbr.update({('y',p):{sub(p,v) for v in D} for p in V})
        nbr.update({('l',p):{add(p,v) for v in D}-U for p in L})
        self.near=[(p,q) for p,q in combinations(self.slots,2)
                   if p[0]==q[0] and nbr[p]&nbr[q]]
        # Either sign in the next layer gives the same test on Y.
        assert max(Counter(n for p in xslots for n in nbr[p]).values())<=2
        order=[]
        while xslots:
            p=xslots.pop()
            site=[p]
            for y in site:
                rest=[q for q in xslots if nbr[q]&nbr[y]]
                site.extend(rest)
                for q in rest:
                    xslots.remove(q)
            assert len(site)<=4
            assert sum(p in site and q in site for p,q in self.near)==len(site)-1
            order.append(len(site))
        print('region',sign,'near pairs',len(self.near),'X paths',sorted(order))
        root=self.sites[0]
        parent={root:None}
        self.tree=[root]
        self.children={x:[] for x in self.sites}
        other=set(self.edges)
        for p in self.tree:
            for edge in self.edges:
                if p not in edge:
                    continue
                q=edge[1] if p==edge[0] else edge[0]
                if q in parent:
                    continue
                other.remove(edge)
                parent[q]=p
                self.children[p].append(q)
                self.tree.append(q)
        assert len(self.tree)==len(self.sites)
        self.chords=sorted(other)
        assert len(self.chords)==(3 if sign==1 else 5)
        self.blocks=[]
        for j in range(1<<len(self.chords)):
            z=Counter(p for i,edge in enumerate(self.chords) if j>>i&1 for p in edge)
            self.blocks.append([(p,z[p]+int(p in self.marks)) for p in self.tree[::-1]])

    def coefficient(self,alpha,gamma,subset):
        # Parity fixes each tree edge once the chords are set.
        tensor=(1,0,alpha,0,gamma)
        hits={p:sum(i in subset for i in self.exterior[p]) for p in self.sites}
        total=F()
        for block in self.blocks:
            edge={}
            deg=Counter()
            for p,j in block:
                k=j+hits[p]+sum(edge[q] for q in self.children[p])
                edge[p]=k%2
                deg[k+k%2]+=1
            if not edge[self.tree[0]]:
                total+=alpha**deg[2]*gamma**deg[4]
        return total/alpha**4

    def evaluate(self,alpha,gamma,prices):
        tensor=(1,0,alpha,0,gamma)
        t=dict(zip('xyl',prices))
        local={}
        for p in self.sites:
            variables=self.exterior[p]
            for j in range(5-len(variables)):
                local[p,j]=sum(prod(t[k] for k,_ in subset)*tensor[j+i]
                               for i in range(len(variables)+1) for subset in combinations(variables,i))
        total=F()
        for block in self.blocks:
            edge={}
            for p,j in block:
                size=len(self.children[p])
                val=[F(),F()]
                for y in product((0,1),repeat=size):
                    w=prod(edge[q][i] for q,i in zip(self.children[p],y))
                    k=j+sum(y)
                    val[0]+=w*local[p,k]
                    if p!=self.tree[0]:
                        val[1]+=w*local[p,k+1]
                edge[p]=val
            total+=edge[self.tree[0]][0]
        return total/alpha**4

    def check(self,tag,info,sgn):
        alpha,gamma,d,r,k=numbers(data[tag][0])
        a,c=abs(alpha),abs(gamma)
        x0,x1,prices=info
        raw=self.coefficient(alpha,gamma,set())
        near=sum(self.coefficient(alpha,gamma,pair) for pair in self.near)
        h=self.coefficient(a,c,set())
        q=Counter()
        for p in combinations(self.slots,2):
            q[p[0][0]+p[1][0]]+=self.coefficient(a,c,p)
        def higher(row):
            values=dict(zip('xyl',row))
            return self.evaluate(a,c,row)-h-sum(m*values[x]*values[y] for (x,y),m in q.items())
        tail0,tail1=higher(x0),k*higher(x1)
        assert tail0>=0 and tail1>=0
        second=sum(prices[s]*m for s,m in q.items())
        centre=raw+alpha**3*near
        bound=(centre+sgn*(second+tail0+tail1))/(1-sgn*(1-d))**len(self.sites)
        print('quadratic sums',*[f'{t} {float(m):.8f}' for t,m in sorted(q.items())])
        print('raw, near, centre, quadratic error, tails, bound',
              *[f'{float(v):.9f}' for v in (raw,near,centre,second,tail0,tail1,bound)])
        return bound


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Run with assertions enabled.')
    plus,minus=Region(1),Region(-1)
    for tag in data:
        info=bounds(tag)
        upper=plus.check(tag,info,1)
        lower=minus.check(tag,info,-1)
        assert upper<lower
        print('PASS',tag,float(upper),'<',float(lower))
