"""Detached current-inventory frequency-weighted raw SBC ranking (not authority)."""
from collections import Counter
import math
import numpy as np
from source_bound_sbc import similarity
from native_flat_scope import require
MODES=('raw','drop_dg','shard_reliability','query_surprise','combined')
def stats(rows,n,bl):
    require(rows and all(len(r['codes'])==4 and all(len(c)==n for c in r['codes'])for r in rows),'nonempty native raw roster')
    m=len(rows);counts=[[Counter(r['codes'][s][b]for r in rows)for b in range(n)]for s in range(4)]
    inactive=tuple((round(.5*(bl-1))+3*i)%bl for i in range(n))
    active=[sum(r['codes'][1][b]!=inactive[b]for r in rows)for b in range(n)]
    collision=[]
    for s in range(4):
        c=Counter(r['codes'][s]for r in rows);pairs=sum(v*(v-1)//2 for v in c.values())
        collision.append((pairs+1)/(m*(m-1)/2+1))
    w=np.array([-math.log(v)for v in collision]);w=w*4/w.sum()if w.sum()>0 else np.ones(4)
    return dict(counts=counts,active=active,collision=collision,weights=w.tolist(),inactive=inactive,n_rows=m)
def weighted_similarity(q,c,s,n,bl,z):
    m=z['n_rows']
    if s!=1:
        w=[-math.log((z['counts'][s][b][q[b]]+1)/(m+bl))for b in range(n)]
        den=sum(w);return sum(v for a,b,v in zip(q,c,w)if a==b)/den if den else 0.
    inactive=z['inactive'];a={i for i in range(n)if q[i]!=inactive[i]};b={i for i in range(n)if c[i]!=inactive[i]}
    w=[-math.log((v+1)/(m+2))for v in z['active']];den=sum(w[i]for i in a|b)
    return sum(w[i]for i in a&b)/den if den else 0.
def rank(query,rows,n,bl,mode):
    require(mode in MODES,'fixed detached scoring mode')
    z=stats(rows,n,bl);sc=[]
    for r in rows:
        v=0.
        for s,(a,b)in enumerate(zip(query,r['codes'])):
            if mode=='drop_dg'and s==1:continue
            val=weighted_similarity(a,b,s,n,bl,z)if mode in ('query_surprise','combined')else similarity(a,b,n,bl,s)
            if val>=.25:v+=val*(1+.05*r['salience'])*(z['weights'][s]if mode in ('shard_reliability','combined')else 1.)
        if v:sc.append((r['episode_id'],v))
    return sorted(sc,key=lambda a:(-a[1],a[0]))[:5],{k:z[k]for k in ('collision','weights','n_rows')}
def audit(rows,n,bl,live=()):
    require(len(rows)>=2,'minimum independent raw rows');out=[]
    for r in rows:
        relevant={a['episode_id']for a in rows if a['key']==r['key'] and a['episode_id']!=r['episode_id']}
        if not relevant:continue
        others=[a for a in rows if a['episode_id']!=r['episode_id']]
        modes={}
        for mode in MODES:
            ranked,z=rank(r['codes'],others,n,bl,mode);ids=[a for a,_ in ranked]
            modes[mode]=dict(top1=bool(ids and ids[0]in relevant),top5=bool(set(ids)&relevant),ids=ids,statistics=z)
        out.append(dict(id=r['episode_id'],relevant=sorted(relevant),modes=modes))
    live_out=[]
    inventory={a['episode_id']for a in rows}
    for r in live:
        if r['resident_count']!=len(rows)or not(set(r['exact_source_ids'])|set(r['declared_slot_ids']))<=inventory:continue
        query=tuple(tuple(c)for c in r['query']);modes={}
        for mode in MODES:
            ranked,z=rank(query,rows,n,bl,mode);ids=[a for a,_ in ranked]
            modes[mode]=dict(ids=ids,source_hit=bool(set(ids)&set(r['exact_source_ids'])),slot_hit=bool(set(ids)&set(r['declared_slot_ids'])))
        live_out.append(dict(source=r['source'],tick=r['tick'],source_ids=r['exact_source_ids'],slot_ids=r['declared_slot_ids'],modes=modes))
    return dict(status='complete',stored_wrapper_queries=out,observed_live_queries=live_out,no_native_return=True)
