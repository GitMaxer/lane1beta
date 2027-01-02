"""Fresh author's U16 families, actual conditional closure finite action ceiling."""
import argparse,json
from pathlib import Path
from hashlib import sha256
from collections import Counter,defaultdict
from dataclasses import replace
from experiments.knowledge_core_unification.goa_yellow.benchmark_upstream_u16_transfer import load_reference,collect_audit,CB,OWNER,PIN
from experiments.knowledge_core_unification.goa_yellow.hkb_direct import bind_hkb_read
from experiments.knowledge_core_unification.goa_yellow.law_catalog import caller_catalog_pin
from experiments.knowledge_core_unification.goa_yellow.proofs import Query
from experiments.knowledge_core_unification.goa_yellow.logical_orchestration import LogicalTask,orchestrate
from experiments.knowledge_core_unification.goa_yellow.samecall_logical_reuse import orchestrate_reused
CAPS=(128,256,384,512,640,768,1024,4096)
METHODS=('reuse_flat','cold_nested','legacy_auto')
SEEDS=(1717,1741)

def literal(w,laws,scope,q):
    assert all(l.head==q.predicate and q.predicate not in l.path for l in laws)
    conflict=False
    def slot(s,r):
        nonlocal conflict
        v={f.obj for f in w.lookup(scope,s,r)}
        if w.schema[r].functional and len(v)>1:conflict=True;return set()
        return v
    direct=slot(q.subject,q.predicate);derived=set()
    if not conflict:
        for l in laws:
            w.check(l,q.subject)
            assert all(w.scope_versions.get(k)==v for k,v in l.fit_versions)
            if l.guard and l.guard[1] not in slot(q.subject,l.guard[0]):continue
            f={q.subject}
            for p in l.path:f={x for s in f for x in slot(s,p)}
            derived.update(f)
    union=direct|derived
    if conflict or w.schema[q.predicate].functional and len(union)>1:return 'conflict',()
    return ('unknown' if not union else 'fact' if not derived-direct else 'conditional_derived',tuple((x,'observed' if x in direct else 'conditional') for x in sorted(union)))

def route(b,w,laws,scope,q,cap,method,fee,expect):
    assert 0<=fee<=cap
    avail=cap-fee
    try:p,pc=caller_catalog_pin(b,w,laws,owner=OWNER,context=scope,budget=replace(CB,max_work_units=min(avail,CB.max_work_units)))
    except ValueError as e:return (False,cap,'pin_deferred',str(e))
    t=LogicalTask(p,laws,q)
    r=orchestrate_reused(b,w,t,budget=avail-pc) if method=='reuse_flat' else orchestrate(b,w,t,budget=avail-pc,policy='cold_nested' if method=='cold_nested' else 'auto')
    cost=fee+pc+r.work
    assert cost<=cap and not r.write_permitted and not r.execution_permitted
    if r.primary_qualified:assert (r.status,r.values)==expect,(method,expect,r.status,r.values,r.reason)
    else:assert not r.values and r.primary is None
    return (r.primary_qualified,cost,r.status,r.reason)

def eval_seed(core,bench,worlds,b,seed):
    split=worlds.generate(1000,seed);laws=tuple(x.law for x in bench.learn(split,seed));assert all(laws)
    cases=[]
    for scope in list(split.vocab)[2:]:
        for sub in split.vocab[scope]:cases.append(('benchmark:held',split.visible,laws,scope,sub,256,core.read(split.visible,laws,scope,sub)))
    audit,checks=collect_audit(core,bench,split,laws);cases+=audit;assert len(cases)==900 and checks['restored_snapshot']
    rows=[]
    for i,(tag,w,laws,scope,sub,ob,oa) in enumerate(cases):
        assert oa.status!='deferred'
        q=Query(sub,laws[0].head);assert w.schema[q.predicate].functional
        expect=literal(w,laws,scope,q)
        shape=tuple(sorted((len(l.path),l.guard is not None,len(l.fit_versions)) for l in laws))
        fee=1+2+sum(2+len(l.path)+int(l.guard is not None) for l in laws)
        trials={}
        for cap in CAPS:
            trials[str(cap)]={m:{str(f):route(b,w,laws,scope,q,cap,m,f,expect) for f in (0,1,fee)} for m in METHODS}
        rows.append(dict(index=i,group=tag,scope=scope,shape=shape,fee=fee,oracle_status=expect[0],trials=trials))
    return rows

def metrics(rs,chosen):return dict(qualified=sum(bool(r[0]) for r in chosen),work=sum(r[1] for r in chosen),refused=sum(not r[0] for r in chosen))
def select(rs,cap,method,fee=0):return [r['trials'][str(cap)][method][str(fee if fee!='feature' else r['fee'])] for r in rs]
def winner(x):return min(x,key=lambda t:(not t[0],t[1],t[2]))
def summary(rs,cap,champion):
    cs=str(cap);a=select(rs,cap,champion);s={'fixed':{m:metrics(rs,select(rs,cap,m)) for m in METHODS},'champion':champion}
    for fee in (0,1,'feature'):
        opts=[winner([(t[0],t[1],m,t[2],t[3]) for m in METHODS for t in (r['trials'][cs][m][str(r['fee'] if fee=='feature' else fee)],)]) for r in rs]
        groups=defaultdict(Counter)
        for r,x,y in zip(rs,a,opts):
            for k in ('family:'+r['group'],'target:'+r['oracle_status']):
                groups[k].update({'n':1,'baseline_qualified':int(x[0]),'oracle_qualified':int(y[0]),'gain':int(y[0] and not x[0]),'loss':int(x[0] and not y[0])})
        s['oracle_'+str(fee)]={**metrics(rs,opts),'wins':sum(y[0] and not x[0] for x,y in zip(a,opts)),'losses':sum(x[0] and not y[0] for x,y in zip(a,opts)),'paired_qualified_cost_saving':sum(x[1]-y[1] for x,y in zip(a,opts) if x[0] and y[0]),'chosen':dict(Counter(y[2] for y in opts)),'groups':groups}
    return s
def main(ref):
    core,_,bench,worlds,pins=load_reference(ref);b=bind_hkb_read(core.read)
    dev=eval_seed(core,bench,worlds,b,SEEDS[0])
    champions={cap:min(METHODS,key=lambda m:(-sum(x[0] for x in select(dev,cap,m)),sum(x[1] for x in select(dev,cap,m)),m)) for cap in CAPS}
    held=eval_seed(core,bench,worlds,b,SEEDS[1])
    return dict(source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),protocol_sha256=sha256(Path(__file__).with_name('U16_OPERATOR_HEADROOM_PROTOCOL.md').read_bytes()).hexdigest(),pinned_author=PIN,source_files=pins,dev_seed=SEEDS[0],held_seed=SEEDS[1],caps=CAPS,dev_summary={str(c):summary(dev,c,champions[c]) for c in CAPS},held_summary={str(c):summary(held,c,champions[c]) for c in CAPS},dev=dev,held=held)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--reference',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    d=main(a.reference);Path(a.output).write_text(json.dumps(d,sort_keys=True)+'\n');print(json.dumps({k:v for k,v in d.items() if k not in ('dev','held')},indent=2))
