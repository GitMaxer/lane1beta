import numpy as np
from goa_navigation import Navigator,Probe,lid,matched_cost

from types import SimpleNamespace as N
from ziwago.memory.native_knowledge_core import NativeKnowledgeCore,HarmonicCode,Layout,Event,digest
rng=np.random.default_rng(42); bank=NativeKnowledgeCore(4)
h=HarmonicCode.from_fields(bank.layout,[rng.normal(size=x) for x in bank.layout.roles])
a=bank.plan(h,[1.]*4,[0.]*4,[0.]*4,2)
assert bank.acquire("p",h,a,Event(h.fingerprint,1,a.zones[0],1,1,1.,True))
a=bank.plan(h,[1.]*4,[0.]*4,[0.]*4,2)
res,calls=bank.recall(h,a); r=res[0]
owner=object()
f=lambda tick:dict(tick=tick,spikes="s",mesh="m",final_source="f",active=[r.page.zone])
prior=dict(position=0,start=0,ticks=1,frames=[f(1)],resonances=[dict(record=r.page.key,zone=r.page.zone,score=r.score,weight=r.weight,fields=list(r.fields))],active=list(a.zones),weights=list(a.weights),deliveries=[])
session=N(owner=owner,source=h,core=bank,core_before=bank.fingerprint(),windows=[prior],ambiguous=False,max_gain=.1)
def make(op,n=1):
    g=Navigator(owner,session);return g,g.plan(op,n)
def rows(p,control=False):
    return [dict(tick=2+i,zone=p.zone,record=l.record,kind=l.kind,tile=l.index,geometry=digest(l.values),dose=.05,base_norm=1.,base="x",afferent="y") for i,l in enumerate(p.matched if control else p.selected)]
for op,n in (("role",1),("fact",1),("trajectory",2)):
    g,p=make(op,n); assert p is not None; assert not set(map(lid,p.selected))&set(map(lid,p.matched)); rr=rows(p); assert g.verify(p,rr,[f(i+2) for i in range(len(rr))])
    assert session.core_before==bank.fingerprint()
    gc,pc=make(op,n); rr2=rows(pc,True);assert gc.verify(pc,rr2,[f(i+2) for i in range(len(rr2))],control=True)
    base=dict(parent="pre",owner="owner",source=h.fingerprint,bank=bank.fingerprint(),prior=p.prior,operator_calls=0,ticks=len(rr))
    ma=dict(base,rows=rr,frames=rr);mb=dict(base,rows=rr2,frames=rr2)
    assert matched_cost(ma,mb)
    for k in ("parent","owner","source","bank","prior"):
        assert not matched_cost(ma,dict(mb,**{k:"wrong"}))
    assert not matched_cost(ma,dict(mb,ticks=len(rr)+1))
    assert not matched_cost(ma,dict(mb,operator_calls=1))
    assert not matched_cost(ma,dict(mb,rows=[dict(rr2[0],dose=float("nan"))]+rr2[1:]))
    assert not matched_cost(ma,dict(mb,rows=[dict(rr2[0],dose=.06)]+rr2[1:]))
for flag in ("dose","geometry","wrong_tick","wrong_zone","same_afferent"):
    g,p=make("fact"); rr=rows(p)
    if flag=="dose":rr[0]["dose"]=0.
    if flag=="geometry":rr[0]["geometry"]="wrong"
    if flag=="wrong_tick":rr[0]["tick"]+=1
    if flag=="wrong_zone":rr[0]["zone"]+=1
    if flag=="same_afferent":rr[0]["afferent"]=rr[0]["base"]
    assert not g.verify(p,rr,[f(2)])
for flag in ("owner","prior","stale","forged"):
    try:
        if flag=="owner":Navigator(object(),session)
        else:
            g,p=make("fact")
            if flag=="prior":prior["ticks"]=2
            if flag=="stale":bank.revision+=1
            g.verify(Probe(p.operation,p.zone,p.selected,p.matched,p.prior) if flag=="forged" else p,rows(p),[f(2)])
    except ValueError:pass
    else:raise AssertionError(flag)
    finally:
        if flag=="prior":prior["ticks"]=1
        if flag=="stale":bank.revision-=1
assert session.core_before==bank.fingerprint()
print("GOA detached actual NKB module: 3 operations +3 matched controls; 9 receipt refusals +27 budget/provenance refusals; immutable bank parity; ZERO physical ticks")


# Source replacement and cap/lifecycle mutation invalidate the original lease.
for flag in ('core','gain','window_count'):
    g,p=make('fact');saved=(session.core,session.max_gain,list(session.windows))
    try:
        if flag=='core':session.core=NativeKnowledgeCore(4)
        elif flag=='gain':session.max_gain=.2
        else:session.windows.append(prior)
        try:g.verify(p,rows(p),[f(2)])
        except ValueError:pass
        else:raise AssertionError(flag)
    finally:session.core,session.max_gain,session.windows=saved
assert not matched_cost(ma,dict(mb,operator_calls=False))
print('Additional lease mutations and boolean cost refused')
