"""Matched memory pages: noisy typed retrieval and protected local acquisition."""
import json
from itertools import product
from collections import Counter
import numpy as np
from ziwago.memory.native_knowledge_core import NativeKnowledgeCore,HarmonicCode,Layout,Event

SEEDS=range(14001,14009)
LAYOUTS=((24,24,16),(22,22,20),(20,20,24))

def one(seed,width,dims):
    rng=np.random.default_rng(seed);lay=Layout(dims,width)
    atoms=[rng.normal(size=(8,n)) for n in dims]
    universe=list(product(range(8),repeat=3))
    chosen=rng.choice(len(universe),24,replace=False)
    keys=[universe[i] for i in chosen]
    bank=NativeKnowledgeCore(4,lay,capacity=32,seed=seed)
    def h(key,noise=0):
        v=[]
        for j,k in enumerate(key):
            a=atoms[j][k];a=a/np.linalg.norm(a)
            if noise:a=a+noise*rng.normal(size=len(a))/np.sqrt(len(a))
            v.append(a)
        return HarmonicCode.from_fields(lay,v)
    def plan(c,adaptive=False,budget=4):
        return bank.plan(c,[1.]*4,[0.]*4,[.4,.4,.4,.4],budget,adaptive=adaptive)
    def event(c,t,z):return Event(c.fingerprint,t,z,3,2,1.,True)
    def ident(key):return ':'.join(map(str,key))
    for t,k in enumerate(keys,1):
        c=h(k);assert bank.acquire(ident(k),c,plan(c),event(c,t,k[2]%4),protected=t<=12)
    protected={p.key:p.fingerprint for p in bank.pages if p.protected}
    results=[]
    for noise in (0.,.4,.8,1.2):
        hit=Counter()
        for key in keys:
            q=h(key,noise);a=plan(q)
            r,_=bank.recall(q,a,limit=1,threshold=-1.)
            hit['typed']+=bool(r and r[0].page.key==ident(key))
            qp,_=bank.compose(q)
            pages=bank.pages
            def cos(x,y):
                return np.dot(x,y)/(np.linalg.norm(x)*np.linalg.norm(y))
            flat=max(pages,key=lambda p:cos(qp,p.payload))
            field=max(pages,key=lambda p:cos(qp[:64],p.payload[:64]))
            hit['flat']+=flat.key==ident(key)
            hit['field_only']+=field.key==ident(key)
            hit['adaptive_top1']+=plan(q,True,1).zones==(key[2]%4,)
        results.append(dict(noise=noise,n=len(keys),**hit))
    # Independent unseen object/relation/context combinations; no held write.
    novel_pool=[k for k in universe if k not in keys]
    held=[novel_pool[i] for i in rng.choice(len(novel_pool),24,replace=False)]
    route={}
    for noise in (0.,.8,1.2):
        hit=Counter()
        for key in held:
            q=h(key,noise);z=key[2]%4
            hit['adaptive_top1']+=plan(q,True,1).zones==(z,)
            hit['adaptive_top2']+=z in plan(q,True,2).zones
            hit['static_top1']+=plan(q,False,1).zones==(z,)
            hit['static_top2']+=z in plan(q,False,2).zones
        route[str(noise)]=dict(n=len(held),**hit)
    # Revise a non-protected context locally; only context, object×context,
    # relation×context may move. Other pages and object×relation bytes persist.
    old=next(p for p in bank.pages if not p.protected)
    before={p.key:p.fingerprint for p in bank.pages};new=old.code.replace('context',rng.normal(size=dims[2]))
    revision=bank.acquire(old.key,new,plan(new),event(new,25,old.zone),role='context',expected_revision=old.revision)
    after=next(p for p in bank.pages if p.key==old.key)
    preserved=all(p.fingerprint==before[p.key] for p in bank.pages if p.key!=old.key)
    untouched=all(after.payload[lay.slices[i]].tobytes()==old.payload[lay.slices[i]].tobytes() for i in (0,1,3))
    hit_new=bank.recall(new,plan(new),limit=1,threshold=-1.)[0][0].page.key==old.key
    stable=all(next(p.fingerprint for p in bank.pages if p.key==k)==v for k,v in protected.items())
    return dict(seed=seed,width=width,roles=list(dims),page_bytes=bank.page_bytes,
                results=results,held_route=route,revision=revision,untouched=untouched,preserved=preserved,
                protected=stable,revised_retrieved=hit_new,protected_count=len(protected))

def run():
    rows=[one(s,w,d) for s,w,d in product(SEEDS,(256,512),LAYOUTS)]
    aggregate=[]
    for w in (256,512):
        for d in LAYOUTS:
            g=[r for r in rows if r['width']==w and tuple(r['roles'])==d]
            for i,noise in enumerate((0.,.4,.8,1.2)):
                c=Counter()
                for r in g:
                    c.update({k:v for k,v in r['results'][i].items() if k!='noise'})
                aggregate.append(dict(width=w,roles=list(d),noise=noise,**c))
    held=[]
    for w in (256,512):
        for d in LAYOUTS:
            g=[r for r in rows if r['width']==w and tuple(r['roles'])==d]
            for noise in ("0.0","0.8","1.2"):
                c=Counter()
                for r in g:c.update(r['held_route'][noise])
                held.append(dict(width=w,roles=list(d),noise=float(noise),**c))
    return dict(schema='nkb_memory_panel.v1',origin='synthetic_numpy',rows=rows,aggregate=aggregate,held_route=held,
                revisions=sum(r['revision'] for r in rows),unrelated_exact=sum(r['preserved'] and r['untouched'] and r['protected'] for r in rows),
                revised_retrieved=sum(r['revised_retrieved'] for r in rows))
if __name__=='__main__':print(json.dumps(run(),indent=2,allow_nan=False))
