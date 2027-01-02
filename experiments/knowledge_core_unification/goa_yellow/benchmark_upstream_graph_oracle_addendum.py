"""Independent connected-subset oracle extension for same pinned transfer."""
import os,hashlib
from itertools import combinations
from pathlib import Path
if __package__:
    from . import benchmark_upstream_graph_pipeline as b
else:
    import benchmark_upstream_graph_pipeline as b
HERE=Path(__file__).parent
LOCK='bd712dbf158d39ae5fd137bcf11a460f599b43b1708ff3b1438f6908a28dcd3a'
original=b.oracle_optima
def connected_oracle(ids,positive,hard,adj,rows,focus):
    old=original(ids,positive,hard,adj,rows,focus)
    if old[3]!='unsupported_large_shape':return old
    if hard or max(map(len,adj.values()),default=0)>4:return old
    return connected_exact(ids,positive,adj)
def connected_exact(ids,positive,adj):
    hard=set();d=max(map(len,adj.values()),default=0);n=len(ids)
    if d>4:raise ValueError('oracle degree')
    limit=max(d+1,d+3,3*d//2+1)
    # Exhaustive finite connected set generation: any connected set with
    # t>1 contains a vertex whose removal leaves connected (leaf of a
    # spanning tree). Hence expanding all t−1 sets covers all t sets.
    layer={frozenset((x,)) for x in ids};allsets=set(layer)
    for size in range(2,limit+1):
        nextset=set()
        for S in layer:
            neighbors=set().union(*(adj[x] for x in S))-S
            for v in neighbors:nextset.add(S|{v})
        layer=nextset;allsets|=layer
    maxima={k:0 for k in ('clique','k3','qc')};maximal=set()
    for S in allsets:
        ws=tuple(sorted(S))
        for kind in maxima:
            if b.valid(ws,positive,hard,kind):maxima[kind]=max(maxima[kind],len(ws))
        if b.valid(ws,positive,hard,'clique') and not any(all(v in adj[x] for x in S) for v in ids if v not in S):maximal.add(S)
    maxima['k3']=max(maxima['k3'],min(3,n),4 if any(not a&c for a,c in combinations(positive,2)) else 0)
    return maxima,maximal,{},'bounded_connected_exact'
def main():
    assert hashlib.sha256((HERE/'UPSTREAM_GRAPH_ORACLE_ADDENDUM.md').read_bytes()).hexdigest()==LOCK
    b.oracle_optima=connected_oracle
    os.environ['GOA_PIPELINE_RESULT']='UPSTREAM_GRAPH_PIPELINE_ORACLE_ADDENDUM.json'
    b.main()
if __name__=='__main__':main()
