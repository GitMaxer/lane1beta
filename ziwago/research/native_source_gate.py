"""Research-only veto using actual native owner source-token receipts."""
from __future__ import annotations
from collections import Counter
import math
from dataclasses import dataclass

def parse_source_key(payload):
    """Native format: source IDs, sentinel -1, target IDs (ignored for matching)."""
    fields=tuple(int(x) for x in payload["key"].split(":"))
    if fields.count(-1)!=1:raise ValueError("invalid native source sentinel")
    cut=fields.index(-1)
    if cut==0 or any(i<0 for i in fields[:cut]) or fields[cut+1:]!=tuple(payload["target_ids"]):raise ValueError("malformed source receipt")
    return fields[:cut]

@dataclass(frozen=True)
class SourceGate:
    recall:float
    purity:float
    minimum:int
    strength:float
    def select(self,row):
        if not (0<=self.recall<=1 and 0<=self.purity<=1 and self.minimum>=1 and math.isfinite(self.strength) and self.strength>=0):raise ValueError("invalid policy")
        sources={int(k):set(v) for k,v in row["sources"].items()}
        counts=Counter(t for s in sources.values() for t in s)
        unique={eid:{t for t in s if counts[t]==1} for eid,s in sources.items()}
        all_unique=set().union(*unique.values()) if unique else set()
        q=set(row["source_query"]);query_rare=q&all_unique
        accepted=[]
        for c in row["comparisons"]:
            eid=c["dht_episode_id"]
            if c["status"]!="positive" or not c["current_owner"] or c["prefix_mismatch_count"]!=0 or c["strength"]<self.strength or eid not in unique:continue
            u=unique[eid];shared=len(u&q)
            if shared>=self.minimum and shared/max(1,len(u))>=self.recall and shared/max(1,len(query_rare))>=self.purity:accepted.append(eid)
        return accepted[0] if len(set(accepted))==1 else None
