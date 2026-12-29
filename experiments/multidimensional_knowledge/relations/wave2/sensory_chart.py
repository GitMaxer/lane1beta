"""Detached unsupervised two-factor chart from noisy same-identity sensor observations.

No supplied factor labels or coordinate partition. A product metric hypothesis
is admitted only if independent repeat halves and full data produce the same
exact rook-graph clique chart. This is a restricted geometric chart, not
identification of semantic latent factors in arbitrary data.
"""
from __future__ import annotations
from dataclasses import dataclass
from collections import defaultdict,deque
import itertools,math
import numpy as np

MAX_IDS=64;MAX_DIM=64;MAX_REPEATS=32;MAX_SEARCH=50000;MIN_GAP=1.20
@dataclass(frozen=True)
class Chart:
    status: str
    coordinates: tuple[tuple[str,tuple[int,int]],...] = ()
    sizes: tuple[int,int] | None = None
    gap_ratio: float | None = None
    half_gaps: tuple[float,...] = ()
    edge_count: int = 0


def require(ok,msg):
    if not ok:raise ValueError(msg)


def validated_means(observations):
    require(type(observations)is dict and 4<=len(observations)<=MAX_IDS,'bounded observed identity set')
    data={};shape=None
    for uid,x in observations.items():
        require(type(uid)is str and 0<len(uid)<=64,'actual stable identity')
        a=np.asarray(x,dtype=np.float64)
        require(a.ndim==2 and 4<=a.shape[0]<=MAX_REPEATS and a.shape[0]%2==0 and 1<=a.shape[1]<=MAX_DIM and np.isfinite(a).all() and np.abs(a).max()<=1e6,'bounded finite actual repeated sensory coordinates')
        if shape is None:shape=a.shape
        require(a.shape==shape,'matched repeat/sensor coordinate counts');data[uid]=a
    return data,{u:v.mean(0)for u,v in data.items()}


def _cliques(neighbors):
    out=[];calls=0
    def rec(r,p,x):
        nonlocal calls
        calls+=1
        if calls>MAX_SEARCH:raise RuntimeError('bounded maximal clique search exceeded')
        if not p and not x:
            if len(r)>=2:out.append(tuple(sorted(r)))
            return
        ux=p|x;pivot=max(sorted(ux),key=lambda u:len(p&neighbors[u]))if ux else None
        todo=sorted(p-(neighbors[pivot]if pivot is not None else set()))
        for v in todo:
            rec(r|{v},p&neighbors[v],x&neighbors[v]);p.remove(v);x.add(v)
    rec(set(),set(neighbors),set());return tuple(sorted(out))


def chart_once(means):
    uid=tuple(sorted(means));dist=[]
    for i,j in itertools.combinations(range(len(uid)),2):
        z=float(np.linalg.norm(means[uid[i]]-means[uid[j]]));require(math.isfinite(z),'finite measured sensory distance');dist.append((z,uid[i],uid[j]))
    dist.sort();values=[x[0]for x in dist]
    if values[0]<=1e-10:return Chart('duplicate_or_zero_sensory_distance')
    ratios=[b/a for a,b in zip(values,values[1:])];cut=max(range(len(ratios)),key=ratios.__getitem__);gap=ratios[cut]
    # Reject no clear empirical distance boundary before graph hypothesis.
    if gap<MIN_GAP:return Chart('no_clear_metric_gap',gap_ratio=gap)
    neighbors={u:set()for u in uid}
    for _,a,b in dist[:cut+1]:neighbors[a].add(b);neighbors[b].add(a)
    try:cliques=_cliques(neighbors)
    except RuntimeError:return Chart('clique_search_bound',gap_ratio=gap)
    if not cliques:return Chart('no_cartesian_cliques',gap_ratio=gap)
    membership={u:tuple(i for i,c in enumerate(cliques)if u in c)for u in uid}
    if any(len(v)!=2 for v in membership.values()):return Chart('not_two_factor_rook_membership',gap_ratio=gap)
    adjacent=[set()for _ in cliques]
    for i,j in itertools.combinations(range(len(cliques)),2):
        intersection=set(cliques[i])&set(cliques[j]);
        if len(intersection)>1:return Chart('non_unique_role_intersection',gap_ratio=gap)
        if intersection:adjacent[i].add(j);adjacent[j].add(i)
    color={0:0};todo=deque((0,))
    while todo:
        i=todo.popleft()
        for j in adjacent[i]:
            if j in color and color[j]==color[i]:return Chart('nonbipartite_clique_chart',gap_ratio=gap)
            if j not in color:color[j]=1-color[i];todo.append(j)
    if len(color)!=len(cliques):return Chart('disconnected_clique_chart',gap_ratio=gap)
    groups=[tuple(sorted(cliques[i]for i in color if color[i]==c))for c in (0,1)];groups.sort()
    if min(map(len,groups))<2 or len(groups[0])*len(groups[1])!=len(uid):return Chart('incomplete_factor_product',gap_ratio=gap)
    if any(len(set(a)&set(b))!=1 for a in groups[0]for b in groups[1]):return Chart('incomplete_factor_intersections',gap_ratio=gap)
    coords={next(iter(set(a)&set(b))):(i,j)for i,a in enumerate(groups[0])for j,b in enumerate(groups[1])}
    # Exact graph certificate: inferred product adjacency equals empirical edge set.
    if any(((a in neighbors[b])!=(sum(x==y for x,y in zip(coords[a],coords[b]))==1))for a,b in itertools.combinations(uid,2)):
        return Chart('graph_not_exact_product',gap_ratio=gap)
    return Chart('learned_chart',tuple(sorted(coords.items())),tuple(map(len,groups)),gap,edge_count=cut+1)


def learn_chart(observations):
    data,means=validated_means(observations);a=chart_once(means)
    # Independent alternating repeat halves, fixed before examining relation tests.
    halves=[chart_once({u:v[i::2].mean(0)for u,v in data.items()})for i in (0,1)]
    gaps=tuple(x.gap_ratio if x.gap_ratio is not None else 0. for x in halves)
    if a.status!='learned_chart':return Chart(a.status,gap_ratio=a.gap_ratio,half_gaps=gaps),means
    if any(x.status!='learned_chart'or x.coordinates!=a.coordinates or x.sizes!=a.sizes for x in halves):return Chart('split_repeat_chart_unstable',gap_ratio=a.gap_ratio,half_gaps=gaps),means
    return Chart('learned_chart',a.coordinates,a.sizes,a.gap_ratio,gaps,a.edge_count),means
