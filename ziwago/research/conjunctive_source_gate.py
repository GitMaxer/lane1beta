"""Research-only contextual source veto for genuinely positive native candidates."""
from __future__ import annotations
from dataclasses import dataclass
from collections import Counter
import math
@dataclass(frozen=True)
class ConjunctiveSourceGate:
    object_coverage:float
    context_coverage:float
    purity:float
    strength:float
    def select(self,sources,query,comparisons,invariant):
        if not all(math.isfinite(x) and 0<=x<=1 for x in (self.object_coverage,self.context_coverage,self.purity,self.strength)):raise ValueError("invalid contextual gate")
        if not sources:return None
        docs={k:set(v) for k,v in sources.items()};common=set.intersection(*docs.values());context=common-set(invariant)
        if not context:return None
        q=set(query);ctx=len(q&context)/len(context)
        if ctx<self.context_coverage:return None
        df=Counter(t for doc in docs.values() for t in doc);unique={i:{t for t in doc if df[t]==1} for i,doc in docs.items()};all_unique=set.union(*unique.values())
        rare=q&all_unique;candidate=[]
        for c in comparisons:
            eid=c["dht_episode_id"]
            if c["status"]!="positive" or c["prefix_mismatch_count"]!=0 or c["strength"]<self.strength or eid not in unique or not unique[eid]:continue
            u=unique[eid];shared=len(u&q)
            if shared and shared/len(u)>=self.object_coverage and shared/max(1,len(rare))>=self.purity:candidate.append(eid)
        return candidate[0] if len(set(candidate))==1 else None
