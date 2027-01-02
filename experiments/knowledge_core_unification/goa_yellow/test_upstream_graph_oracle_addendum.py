import unittest,random
from itertools import combinations
if __package__:
    from .benchmark_upstream_graph_oracle_addendum import connected_exact
    from .benchmark_upstream_graph_pipeline import oracle_optima
else:
    from benchmark_upstream_graph_oracle_addendum import connected_exact
    from benchmark_upstream_graph_pipeline import oracle_optima

class TestConnectedOracle(unittest.TestCase):
    def compare(self,n,edges):
        ids=tuple(map(str,range(n)));adj={k:set() for k in ids};pos=set()
        for i,j in edges:
            a,b=ids[i],ids[j];adj[a].add(b);adj[b].add(a);pos.add(frozenset((a,b)))
        if max(map(len,adj.values()),default=0)>4:return
        a=connected_exact(ids,pos,adj);b=oracle_optima(ids,pos,set(),adj,{},None)
        self.assertEqual(a[:2],b[:2])
    def test_all_small(self):
        for n in range(1,6):
            pairs=tuple(combinations(range(n),2))
            for mask in range(1<<len(pairs)):self.compare(n,tuple(p for i,p in enumerate(pairs) if mask>>i&1))
    def test_random(self):
        rng=random.Random(114301)
        for n in (6,8,10):
            for _ in range(30):
                deg=[0]*n;edges=[]
                for i,j in combinations(range(n),2):
                    if rng.random()<.35 and deg[i]<4 and deg[j]<4:edges.append((i,j));deg[i]+=1;deg[j]+=1
                self.compare(n,edges)
if __name__=='__main__':unittest.main()
