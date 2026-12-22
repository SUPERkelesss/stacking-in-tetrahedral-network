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
    # For each of the six triples follow the opposite edge of the first
    # hexagon, then the next two hexagons along the same straight line.
    rays = []
    for a,b in cuts:
        paths = []
        seen = base.copy()
        for j in range(3):
            t, = (neighbours(a)&neighbours(b))-seen
            assert a[2]==b[2] and a not in seen and b not in seen
            paths.append((a,t,b))
            seen.update(paths[-1])
            if j==2:
                break
            u, = neighbours(t)-seen
            x,y = sorted(neighbours(u)-seen)
            paths.append((x,u,y))
            seen.update(paths[-1])
            (a,b), = [(p,q) for p in neighbours(x)-seen for q in neighbours(y)-seen
                      if (neighbours(p)&neighbours(q))-seen]
        ray = {p for tri in paths for p in tri}
        assert len(ray)==15 and not (ray & base)
        # No two side exits can coincide for any initial set of triples.
        prefix = set()
        for k,tri in enumerate(paths,1):
            prefix.update(tri)
            overlap = [(p,q) for p in prefix for q in neighbours(p)&base]
            assert len(overlap)==2
            exits = [q for p in prefix for q in neighbours(p)-base-prefix]
            assert len(exits)==2*k+(1 if k%2 else 2)
            assert len(set(exits))==len(exits)
        rays.append(ray | exterior(ray))
    # Check all independent stopping choices at once by disjointness
    # of the closed neighbourhoods (including the three extra exits).
    for A,B in combinations(rays,2):
        assert A.isdisjoint(B)
    assert all(A.isdisjoint(extra) for A in rays)
    print('02',code,'core and rim',len(core),len(rim),
          'straight strips',len(rays),'extra',len(extra))


if __name__=='__main__':
    check(False)
    check(True)
