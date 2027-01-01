"""Ephemeral proof reuse within exact current typed path batch.
Never cache a complete answer across source cuts or omit hidden competitors.
Bound cache by actual serialized result and object heap; fall back on same
actual source proof when cap reached. Every graph recomputes all scores.
"""
from experiments.knowledge_core_unification.hkb.contract import encode,require
from experiments.knowledge_core_unification.purple_hkb_compact_issuance_jan01.accounting import heap
from deep30strict import PathCue,dp_strict,record_route
from path31 import BridgePublic,BridgeIndex,BridgeRecord,graph_bridge,frame_bridge

class Cache:
    def __init__(self,a,b,budget):
        require(type(b)is BridgeIndex and b.a is a and type(budget)is int and 0<=budget<=8<<20,'actual bounded current bridge cache')
        self.a=a;self.b=b;self.budget=budget;self.state=a.state;self.issue=b.issue;self.routes={};self.bridges={};self.opts={};self.bytes=0;self.peak=0;self.hits={'route':0,'bridge':0,'options':0};self.miss=dict(self.hits);self.fallback=0
        self.current()
    def current(self):
        self.b.current();require(self.a is self.b.a and self.a.state==self.state and self.b.issue is self.issue,'stale batch-only proof')
    def reserve(self,d,k,v):
        # Exclude no returned proof content from cache accounting. Cap one
        # ephemeral cache including keys and values; no persistent cache.
        d[k]=v;size=heap((self.routes,self.bridges,self.opts))
        if size>self.budget:d.pop(k);self.fallback+=1
        else:self.bytes=size;self.peak=max(size,self.peak)
    def route(self,a,k,cue):
        self.current();require(a is self.a,'foreign factor view')
        key=(k,encode(cue.rows))
        if key in self.routes:self.hits['route']+=1;return self.routes[key]
        self.miss['route']+=1;v=record_route(a,k,cue);self.current();self.reserve(self.routes,key,v);return v
    def read(self,r):
        self.current();require(type(r)is BridgeRecord and r is self.b.records.get(r.key),'foreign bridge record')
        if r.key in self.bridges:self.hits['bridge']+=1;return self.bridges[r.key]
        self.miss['bridge']+=1;v=self.b.read(r);self.current();self.reserve(self.bridges,r.key,v);return v
    def options(self,node,origin,dest):
        self.current();k=(node,origin,dest)
        if k in self.opts:self.hits['options']+=1;return self.opts[k]
        self.miss['options']+=1;v=self.b.options(*k);self.current();self.reserve(self.opts,k,v);return v
    def metrics(self):
        return dict(hits=self.hits,misses=self.miss,cache_heap=self.bytes,peak_cache_heap=self.peak,budget=self.budget,fallbacks=self.fallback,scope='one unchanged actual source cut; no cache retained')

def issue(public,queries,*,budget=1<<20):
    require(type(public)is BridgePublic and type(queries)is tuple and 1<=len(queries)<=8 and all(type(q)is PathCue for q in queries) and type(budget)is int and 0<=budget<=8<<20,'bounded typed exact current path batch')
    st=public.current_surface();a=public.public.a;b=public.index
    if st[1]is None or public.retired or public.public.retired or a.state!=st or b.state!=st:
        out=tuple(public.solve(q)for q in queries);require(public.current_surface()==st,'source changed during refusal batch')
        return out,dict(status='current_unavailable',hits={},misses={},cache_heap=0)
    cache=Cache(a,b,budget);out=[]
    for q in queries:
        try:
            graph=graph_bridge(a,cache,q,route_fn=cache.route);result,_=dp_strict(graph)
            # Issue only from the actual original BridgeIndex and factor
            # authority, never the temporary proxy as factual authority.
            frame=frame_bridge(a,b,q,graph,result)
        except (ValueError,TypeError,AttributeError,KeyError,IndexError):
            frame=public.solve(q)
        out.append(frame)
    cache.current();require(public.current_surface()==st,'source changed during batch')
    return tuple(out),cache.metrics()

def verify(prior,public,queries,*,budget=1<<20):
    try:return type(prior)is tuple and prior==issue(public,queries,budget=budget)[0]
    except (ValueError,TypeError,AttributeError,KeyError,IndexError,OverflowError):return False
