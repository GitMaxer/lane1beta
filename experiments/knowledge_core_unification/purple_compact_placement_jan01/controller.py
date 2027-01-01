"""Bounded pre-outcome request reservoir and two-page placement proposals.
History contains addresses/source-operation keys only, never answers/values.
"""
from collections import Counter,deque
from dataclasses import dataclass
from itertools import combinations
from time import perf_counter
from ..hkb.contract import encode,require
from ..hkb.budget_pages import _bucket,CAP
from ..purple_compact_sole_jan01.carrier import facets,raw_cost
from .gate import MigrationPlan,PlacementGate

@dataclass(frozen=True)
class PlacementPolicy:
    history_bytes:int=128<<10
    requests:int=64
    recent_requests:int=32
    revisions:int=48
    maintenance_interval:int=16
    horizon:int=96
    min_relative:float=.05
    amortization:float=1.25
    churn_weight:float=.35
    cooldown_intervals:int=2
    max_pairs:int=6
    max_swaps:int=64
    max_geometry_candidates:int=8
    def __post_init__(self):
        require(type(self.history_bytes)is int and 0<=self.history_bytes<=16<<20 and all(type(x)is int and x>0 for x in (self.requests,self.recent_requests,self.revisions,self.maintenance_interval,self.horizon,self.cooldown_intervals,self.max_pairs,self.max_swaps,self.max_geometry_candidates)),'bounded placement policy')
        require(0<=self.min_relative<=1 and 0<=self.amortization<=100 and 0<=self.churn_weight<=100,'structural objective')

def bytes_for(keys):return len(encode(keys))+24

def rank_weight(slots,width):
    n=facets(slots);return 1.+(2*n)**2/512.+width/512.+len(slots)*.04

def revise_weight(slots,width):return (len(slots)+facets(slots)/8.+width/256.)

def fits(ss,width):
    n=facets(ss);return bool(ss)and 4*n<=width and(len(ss)==1 or 4*n<=width*CAP)

def score(requests,revisions,partitions,churn_weight):
    mapping={s.key:i for i,(ss,w,g)in enumerate(partitions)for s in ss};weights=[rank_weight(ss,w)for ss,w,_ in partitions];rw=[revise_weight(ss,w)for ss,w,_ in partitions]
    read_cost=0.;touches=0
    for batch in requests:
        hit={mapping[k]for k in batch if k in mapping};touches+=len(hit);read_cost+=sum(weights[i]for i in hit)
    churn=0.
    for batch in revisions:
        hit={mapping[k]for k in batch if k in mapping};churn+=sum(rw[i]for i in hit)
    return 4*touches+.25*read_cost+churn_weight*churn,touches,read_cost,churn

class Controller:
    def __init__(self,policy=PlacementPolicy()):
        require(type(policy)is PlacementPolicy,'typed placement policy');self.policy=policy;self.requests=deque();self.revisions=deque();self.cooldown={};self.bytes=0;self.tick=0;self.stats=Counter()
    def _trim(self):
        while self.bytes>self.policy.history_bytes:
            if self.requests:self.bytes-=self.requests.popleft()[1]
            elif self.revisions:self.bytes-=self.revisions.popleft()[1]
            elif self.cooldown:
                k=next(iter(self.cooldown));self.bytes-=self.cooldown.pop(k)[1]
            else:break
        assert self.bytes<=self.policy.history_bytes
    def observe(self,keys):
        require(type(keys)is tuple and 0<len(keys)<=256,'bounded request metadata');k=tuple(dict.fromkeys(keys));cost=bytes_for(k);self.tick+=1;self.requests.append((k,cost));self.bytes+=cost
        while len(self.requests)>self.policy.requests:self.bytes-=self.requests.popleft()[1]
        for key,(when,b)in tuple(self.cooldown.items()):
            if self.tick-when>=self.policy.cooldown_intervals*self.policy.maintenance_interval:self.bytes-=b;del self.cooldown[key]
        self._trim()
    def revise(self,keys):
        k=tuple(dict.fromkeys(keys));cost=bytes_for(k);self.revisions.append((k,cost));self.bytes+=cost
        while len(self.revisions)>self.policy.revisions:self.bytes-=self.revisions.popleft()[1]
        self._trim()
    def committed(self,plan):
        for ss,_,_ in plan.partitions:
            for s in ss:
                if s.key in self.cooldown:self.bytes-=self.cooldown[s.key][1]
                b=bytes_for(s.key);self.cooldown[s.key]=(self.tick,b);self.bytes+=b
        self._trim();self.stats['migrations']+=1
    def accounting(self):return dict(self.stats,history_bytes=self.bytes,history_budget=self.policy.history_bytes,requests=len(self.requests),revisions=len(self.revisions),cooldown=len(self.cooldown),tick=self.tick)
    def propose(self,gate):
        require(type(gate)is PlacementGate and gate.issued.current(),'qualified placement controller');p=self.policy;t=perf_counter();old=gate.issued;m=old.memory
        if self.tick%p.maintenance_interval or len(self.requests)<p.maintenance_interval:return None,dict(status='not_due',ms=0.)
        req=[x for x,_ in list(self.requests)[-p.recent_requests:]];rev=[x for x,_ in self.revisions];pairs=Counter()
        for batch in req:
            ids=sorted({m._index[k]for k in batch if k in m._index})
            for i,j in combinations(ids,2):
                if _bucket(m.pages[i].slots[0])==_bucket(m.pages[j].slots[0]):
                    # Favor co-read subsets that could physically fit together.
                    ss=[s for q in (m.pages[i],m.pages[j])for s in q.slots if s.key in batch]
                    pairs[(i,j)]+=2 if 4*facets(ss)<=max(m.pages[i].width,m.pages[j].width)*CAP else 1
        ranked=sorted(pairs,key=lambda x:(-pairs[x],x));candidates=[];tested=0
        for i,j in ranked[:p.max_pairs]:
            a,b=m.pages[i],m.pages[j];union=a.slots+b.slots
            if len(union)>48 or any(s.key in self.cooldown for s in union):continue
            original=((a.slots,a.width,a.geo),(b.slots,b.width,b.geo));before=score(req,rev,original,p.churn_weight)
            if before[0]<=0:continue
            keyset={s.key for s in union};req2=[tuple(k for k in q if k in keyset)for q in req];rev2=[tuple(k for k in q if k in keyset)for q in rev]
            # A two-page move can save at most one touch per batch that
            # currently touches both pages. If even that upper bound cannot
            # amortize migration, skip candidate generation entirely.
            ka={s.key for s in a.slots};kb={s.key for s in b.slots};upper=sum(bool(set(q)&ka)and bool(set(q)&kb)for q in req2);work=12+.8*len(union)+facets(union)/24
            if upper/max(1,len(req))*p.horizon<p.amortization*work:self.stats['pruned_pairs']+=1;continue
            affinity=Counter()
            for q in req2:
                for x,y in combinations(sorted(set(q)),2):affinity[(x,y)]+=1
            def aff(x,y):return affinity[tuple(sorted((x,y)))]
            swaps=sorted(((x,y)for x in a.slots for y in b.slots),key=lambda xy:(-(sum(aff(xy[0].key,s.key)for s in b.slots if s!=xy[1])+sum(aff(xy[1].key,s.key)for s in a.slots if s!=xy[0])),xy[0].key,xy[1].key))[:p.max_swaps]
            options=[]
            for x,y in swaps:options.append((tuple(s for s in a.slots if s!=x)+(y,),tuple(s for s in b.slots if s!=y)+(x,)))
            for x in a.slots:options.append((tuple(s for s in a.slots if s!=x),b.slots+(x,)))
            for y in b.slots:options.append((a.slots+(y,),tuple(s for s in b.slots if s!=y)))
            # Greedy affinity cluster variants, fixed target facet occupancy.
            seeds=sorted(union,key=lambda s:(-sum(aff(s.key,x.key)for x in union if x!=s),s.key))[:4]
            for seed in seeds:
                left=[seed];right=[s for s in union if s!=seed];target=facets(a.slots)
                while right and (facets(left)<target or not fits(right,b.width)):
                    viable=[s for s in right if fits(tuple(left)+(s,),a.width)]
                    if not viable:break
                    z=max(viable,key=lambda s:(sum(aff(s.key,x.key)for x in left),-s.mask.bit_count(),s.key));left.append(z);right.remove(z)
                options.append((tuple(left),tuple(right)))
            # Frequent actual co-read subsets seed a partition directly, rather
            # than assuming address order or rank alone reflects semantic locality.
            frequent=Counter(tuple(sorted(set(q)))for q in req2 if len(q)>=2 and any(k in {s.key for s in a.slots}for k in q)and any(k in {s.key for s in b.slots}for k in q))
            for subset,_ in frequent.most_common(8):
                left=[s for s in union if s.key in subset];right=[s for s in union if s.key not in subset]
                if not fits(left,a.width):continue
                while right and not fits(right,b.width):
                    viable=[s for s in right if fits(tuple(left)+(s,),a.width)]
                    if not viable:break
                    z=max(viable,key=lambda s:(sum(aff(s.key,x.key)for x in left),-s.mask.bit_count(),s.key));left.append(z);right.remove(z)
                options.append((tuple(left),tuple(right)))
            seen=set()
            for sa,sb in options:
                sa=tuple(sorted(sa,key=lambda s:s.key));sb=tuple(sorted(sb,key=lambda s:s.key));sig=(sa,sb)
                if sig in seen or sig==(a.slots,b.slots)or not fits(sa,a.width)or not fits(sb,b.width):continue
                seen.add(sig);tested+=1;plan=((sa,a.width,a.geo),(sb,b.width,b.geo));after=score(req2,rev2,plan,p.churn_weight);savings=before[0]-after[0];touch_savings=before[1]-after[1];benefit=touch_savings/max(1,len(req))*p.horizon;work=12+.8*len(union)+facets(union)/24
                if touch_savings<2 or savings/before[0]<p.min_relative or benefit<p.amortization*work:continue
                # No combined durable increase is promised until candidate issue;
                # conservative raw replacement check prior to geometry work.
                if sum(raw_cost(ss,w,g)for ss,w,g in plan)>sum(raw_cost(q.slots,q.width,q.geo)for q in (a,b)):continue
                candidates.append((benefit-p.amortization*work,MigrationPlan(old,old.epoch,old.source_seal,old.generation,(i,j),plan,before[0],after[0],benefit,work,gate.policy.layout_budget,gate.combined_budget),before,after))
        checked=0;status='no_gain';winner=None;diag={}
        for gain,cand,before,after in sorted(candidates,key=lambda x:(-x[0],x[1].indices))[:p.max_geometry_candidates]:
            checked+=1
            if not all(gate.geometry.check(ss,w,g) is not None for ss,w,g in cand.partitions):continue
            winner=cand;status='proposed';diag=dict(predicted_before=before[0],predicted_after=after[0],observed_touches_before=before[1],observed_touches_after=after[1],benefit=cand.predicted_benefit,estimated_work=cand.estimated_work);break
        self.stats['maintenance']+=1;self.stats['candidate_partitions']+=tested;self.stats['geometry_candidates']+=checked;self.stats['proposals']+=int(winner is not None)
        return winner,dict(status=status,ms=(perf_counter()-t)*1e3,tested=tested,checked=checked,pairs=len(pairs),**diag)
