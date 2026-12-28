"""Research-only native positive vote veto using unique co-occurrence pairs.

Individually reused tokens can bind a context and item without an externally
provided role parser. No target tokens or new candidate IDs are consumed.
"""
from itertools import combinations
from collections import Counter
import math
def pair_index(sources):
    docs={k:set(v) for k,v in sources.items()}
    df=Counter(t for d in docs.values() for t in d)
    eligible={t for t,f in df.items() if 1<f<len(docs)}
    pairs={k:set(combinations(sorted(d&eligible),2)) for k,d in docs.items()}
    counts=Counter(p for v in pairs.values() for p in v)
    return {k:{p for p in v if counts[p]==1} for k,v in pairs.items()}
def select(sources,query,comparisons,coverage,purity,strength,minimum=1):
    if not all(math.isfinite(x) and 0<=x<=1 for x in (coverage,purity,strength)) or minimum<1:raise ValueError("invalid pair policy")
    index=pair_index(sources);q=set(query);all_pairs=set().union(*index.values());observed={p for p in all_pairs if set(p)<=q}
    allowed=[]
    for c in comparisons:
        eid=c["dht_episode_id"]
        if c["status"]!="positive" or c["prefix_mismatch_count"]!=0 or c["strength"]<strength or eid not in index or not index[eid]:continue
        matched=len(index[eid]&observed)
        if matched>=minimum and matched/len(index[eid])>=coverage and matched/max(1,len(observed))>=purity:allowed.append(eid)
    return allowed[0] if len(set(allowed))==1 else None
