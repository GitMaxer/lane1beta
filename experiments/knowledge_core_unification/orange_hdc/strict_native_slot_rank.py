"""Exact within-current-source slot raw score, no geometric cross-slot leakage."""
from native_flat_scope import require
from source_bound_sbc import similarity,key_bytes
import math
def rank_slot(query,roster,key,n,bl,top_k):
    key_bytes(key);require(type(top_k)is int and top_k>=1 and type(query)is tuple and len(query)==4 and all(type(c)is tuple and len(c)==n and all(type(x)is int and 0<=x<bl for x in c)for c in query),'bounded raw current query')
    rows=[]
    for eid,v in roster.items():
        if v['key']!=key:continue
        c=v['codes'];require(type(eid)is int and eid>=0 and type(c)is tuple and len(c)==4 and all(type(z)is tuple and len(z)==n and all(type(x)is int and 0<=x<bl for x in z)for z in c) and math.isfinite(v['salience']),'current exact resident code')
        ss=[similarity(a,b,n,bl,j)for j,(a,b)in enumerate(zip(query,c))]
        score=sum(z*(1+.05*v['salience'])for z in ss if z>=.25);hits=sum(z>=.25 for z in ss)
        if hits:rows.append((eid,score,hits))
    return sorted(rows,key=lambda z:(-z[1],z[0]))[:top_k]
