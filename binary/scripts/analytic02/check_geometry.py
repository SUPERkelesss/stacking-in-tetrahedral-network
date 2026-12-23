"""Verify the geometry of the two six-strip bounds using lattice addresses."""
from itertools import combinations

D = ((0,0),(1,0),(0,1))


def neighbours(p):
    x,y,i = p
    return {(x+(1-2*i)*u,y+(1-2*i)*v,1-i) for u,v in D}


def exterior(A):
    return set().union(*(neighbours(p) for p in A))-A


def ring(inside,seeds):
    # Build the whole perimeter independently of the chosen order.
    incoming = exterior(inside)
    assert incoming==set(seeds) and len(seeds)==len(incoming)
    outer = exterior(inside | incoming)
    rim = incoming | outer
    for p in rim:
        assert len(neighbours(p)&rim)==2
        assert len(neighbours(p)&inside)==int(p in incoming)
    order = [seeds[0]]
    first = next(iter(neighbours(seeds[0])&rim))
    order.append(first)
    while True:
        z, = (neighbours(order[-1])&rim)-{order[-2]}
        if z==order[0]:
            break
        assert z not in order
        order.append(z)
    assert len(order)==len(rim)
    if [z for z in order if z in incoming]!=seeds:
        order = order[:1]+order[:0:-1]
    assert [z for z in order if z in incoming]==seeds
    out = [z for z in order if z in outer]
    tail = [next(iter(neighbours(z)-inside-rim)) for z in out]
    assert len(tail)==len(set(tail))
    return order,out,tail


def check(star):
    if star:
        cycle = [(0,0,1),(0,-1,0),(1,-1,1),(1,-1,0),
                 (1,0,1),(1,0,0),(1,1,1),(0,1,0),
                 (0,1,1),(-1,1,0),(-1,1,1),(-1,0,0)]
        core = set(cycle)|{(0,0,0)}
        assert {(x,y,1) for x,y in D}==neighbours((0,0,0))
        assert set(cycle[::4])==neighbours((0,0,0))
        code = 'L01'*3
    else:
        cycle = [(0,0,1),(-1,0,0),(-1,0,1),(-1,-1,0),(0,-1,1),(0,-1,0)]
        core = set(cycle)
        assert set(cycle[::2])=={(-x,-y,1) for x,y in D}
        code = '01'*3
    assert all(p in neighbours(q) for p,q in zip(cycle,cycle[1:]+cycle[:1]))
    seeds = [next(iter(neighbours(p)-core)) for p in cycle if neighbours(p)-core]
    rim,out,tails = ring(core,seeds)
    n = len(rim)
    inner = []
    cuts = []
    extra = []
    for c,p in zip(code,seeds):
        j = rim.index(p)
        assert p[2]==int(c!='0')
        a,b = rim[(j-1)%n],rim[(j+1)%n]
        if c=='L':
            inner.extend([p,b])
            assert b in out
            extra.append(tails[out.index(b)])
        else:
            inner.extend([a,p,b])
            assert a in out and b in out
            cuts.append((tails[out.index(a)],tails[out.index(b)]))
    assert len(inner)==len(rim)
    assert all(a in neighbours(b) for a,b in zip(inner,inner[1:]+inner[:1]))
    assert set(inner)==set(rim)
    assert len(cuts)==6
    base = core | set(rim)
    assert set(tails)==exterior(base)
    rays = []
    shoulders = {}
    long_tips = set()
    for r,(a,b) in enumerate(cuts):
        paths = []
        seen = base.copy()
        for k in range(3):
            t, = (neighbours(a)&neighbours(b))-seen
            assert a[2]==b[2]==r%2 and a not in seen and b not in seen
            paths.append((a,t,b))
            seen.update(paths[-1])
            if k==2:
                break
            u, = neighbours(t)-seen
            x,y = sorted(neighbours(u)-seen)
            paths.append((x,u,y))
            seen.update(paths[-1])
            (a,b), = [(p,q) for p in neighbours(x)-seen for q in neighbours(y)-seen
                      if (neighbours(p)&neighbours(q))-seen]
        ray = {p for tri in paths for p in tri}
        assert len(ray)==15 and not (ray & base)
        rays.append(ray)
        for k in (0,1):
            U,V = paths[2*k:2*k+2]
            ends = [next(iter(neighbours(p)-ray-base)) for p in (U[0],U[2])]
            far = {next(iter(neighbours(p)-ray-base)) for p in (V[0],V[2])}
            for j,A in enumerate(ends):
                B, = neighbours(A)&far
                assert A[2]==1-r%2 and B[2]==r%2
                shoulders[r,k,j] = (A,B)
        tips = [q for p in paths[-1] for q in neighbours(p)-ray-base]
        assert len(tips)==3 and len(long_tips|set(tips))==len(long_tips)+3
        long_tips.update(tips)
        cut = [p for p in ray for q in neighbours(p)-base-ray]
        assert len(cut)==11

    arms = set().union(*rays)
    sides = {p for pair in shoulders.values() for p in pair}
    assert len(arms)==90 and len(sides)==48
    assert len(base|arms|sides|set(extra))==len(base)+90+48+len(extra)
    # Links across each sector of the first ring. A two-step detour
    # through X,Y occurs precisely when the extra pair L intervenes.
    bridges = []
    touch = {}
    for r in range(6):
        a = shoulders[(r-1)%6,0,1][0]
        b = shoulders[r,0,0][0]
        if star and r%2==0:
            x = extra[r//2]
            y, = neighbours(x)&neighbours(b)
            assert x[2]==1 and y[2]==0 and x in neighbours(a)
            bridges.append((x,y))
            touch[a],touch[b] = x,y
        else:
            assert b in neighbours(a)
            touch[a],touch[b] = b,a
    region = base|arms|sides|{p for pair in bridges for p in pair}
    assert len(region)==len(base)+90+48+2*len(extra)
    assert exterior(base|arms)==sides|long_tips|set(extra)
    for (r,k,j),(a,b) in shoulders.items():
        assert len(neighbours(a)&rays[r])==len(neighbours(b)&rays[r])==1
        assert len(neighbours(a)&region)==3-k and len(neighbours(b)&region)==2
        if k==0:
            assert touch[a] in neighbours(a)
    for x,y in bridges:
        assert len(neighbours(x)&base)==1 and len(neighbours(y)&region)==2
    # All free stubs in the maximal diagram end at different vertices.
    # In a shorter diagram an omitted side or bridge pair can receive
    # only corner edges, one per site. Stopped rays have both cuts zero.
    free = [q for p in region for q in neighbours(p)-region]
    assert len(free)==len(set(free))==54+len(extra)
    for q in free:
        p, = neighbours(q)&region
        assert p in sides or p in {y for x,y in bridges} or q in long_tips
    print('02',code,'core and rim',len(core),len(rim),'rays',len(rays),
          'side pairs',len(shoulders),'bridges',len(bridges),'free ends',len(free))


if __name__=='__main__':
    check(False)
    check(True)
