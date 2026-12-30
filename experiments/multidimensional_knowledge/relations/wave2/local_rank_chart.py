"""C2b separate local-rank product chart hypothesis.

Candidate degrees derive only from factor pairs of the observed identity count.
No true factor size, coordinate, heldout relation target, or global gap supplied.
A chart requires symmetric local neighborhood with a fixed minimum rank gap,
exact product graph certificate, and independent repeat-half full agreement.
"""
from __future__ import annotations
from collections import deque
import itertools,math
import numpy as np
from sensory_chart import Chart,validated_means,_cliques,require

MIN_LOCAL_RADIUS_RATIO=1.02


def certify(neighbors):
    uid=tuple(sorted(neighbors));n=len(uid)
    try:cliques=_cliques(neighbors)
    except RuntimeError:return None
    if not cliques:return None
    if any(sum(u in c for c in cliques)!=2 for u in uid):return None
    adjacent=[set()for _ in cliques]
    for i,j in itertools.combinations(range(len(cliques)),2):
        inter=set(cliques[i])&set(cliques[j])
        if len(inter)>1:return None
        if inter:adjacent[i].add(j);adjacent[j].add(i)
    color={0:0};todo=deque((0,))
    while todo:
        i=todo.popleft()
        for j in adjacent[i]:
            if j in color and color[j]==color[i]:return None
            if j not in color:color[j]=1-color[i];todo.append(j)
    if len(color)!=len(cliques):return None
    groups=[tuple(sorted(cliques[i]for i in color if color[i]==c))for c in (0,1)];groups.sort()
    if min(map(len,groups))<2 or len(groups[0])*len(groups[1])!=n:return None
    if any(len(set(a)&set(b))!=1 for a in groups[0]for b in groups[1]):return None
    coords={next(iter(set(a)&set(b))):(i,j)for i,a in enumerate(groups[0])for j,b in enumerate(groups[1])}
    if any(((a in neighbors[b])!=(sum(x==y for x,y in zip(coords[a],coords[b]))==1))for a,b in itertools.combinations(uid,2)):return None
    return tuple(sorted(coords.items())),tuple(map(len,groups))


def once(means):
    uid=tuple(sorted(means));n=len(uid);neighbors_dist={u:sorted((float(np.linalg.norm(means[u]-means[v])),v)for v in uid if v!=u)for u in uid}
    require(all(math.isfinite(z)for u in uid for z,_ in neighbors_dist[u]),'finite local neighbor distances')
    if any(v[0][0]<=1e-10 for v in neighbors_dist.values()):return Chart('duplicate_or_zero_sensory_distance')
    degrees=set(a+n//a-2 for a in range(2,math.isqrt(n)+1)if n%a==0)
    if not degrees:return Chart('no_two_factor_cardinality')
    candidates=[];best_gap=0.
    for degree in sorted(degrees):
        if not 0<degree<n-1:continue
        gap=min(v[degree][0]/v[degree-1][0]for v in neighbors_dist.values());best_gap=max(best_gap,gap)
        if gap<MIN_LOCAL_RADIUS_RATIO:continue
        N={u:{v for _,v in neighbors_dist[u][:degree]}for u in uid}
        if any((u in N[v])!=(v in N[u])for u,v in itertools.combinations(uid,2)):continue
        out=certify(N)
        if out is not None:candidates.append((out,gap,n*degree//2))
    if len(candidates)!=1:return Chart('missing_or_ambiguous_local_product_chart',gap_ratio=best_gap)
    (coords,sizes),gap,edges=candidates[0]
    return Chart('learned_chart',coords,sizes,gap,edge_count=edges)


def learn_local_rank_chart(observations):
    data,means=validated_means(observations);a=once(means);halves=[once({u:v[i::2].mean(0)for u,v in data.items()})for i in (0,1)];gaps=tuple(x.gap_ratio or 0. for x in halves)
    if a.status!='learned_chart':return Chart(a.status,gap_ratio=a.gap_ratio,half_gaps=gaps),means
    if any(x.status!='learned_chart'or x.coordinates!=a.coordinates or x.sizes!=a.sizes for x in halves):return Chart('split_repeat_chart_unstable',gap_ratio=a.gap_ratio,half_gaps=gaps),means
    return Chart('learned_chart',a.coordinates,a.sizes,a.gap_ratio,gaps,a.edge_count),means
