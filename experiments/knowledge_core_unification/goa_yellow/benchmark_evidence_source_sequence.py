"""Actual HKB same-call source qualification reuse vs cold evidence sequence."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
try:
    from .evidence_source_sequence import *
    from .benchmark_proofs_hkb import load_core
    from .hkb_direct import bind_hkb_read
    from .law_catalog import caller_catalog_pin
    from .benchmark_nested_evidence_projection import fixture
    from .test_nested_evidence_obligations import oracle_plans,normalized
except ImportError:
    from evidence_source_sequence import *
    from experiments.knowledge_core_unification.goa_yellow.benchmark_proofs_hkb import load_core
    from experiments.knowledge_core_unification.goa_yellow.hkb_direct import bind_hkb_read
    from experiments.knowledge_core_unification.goa_yellow.law_catalog import caller_catalog_pin
    from experiments.knowledge_core_unification.goa_yellow.benchmark_nested_evidence_projection import fixture
    from experiments.knowledge_core_unification.goa_yellow.test_nested_evidence_obligations import oracle_plans,normalized

FAMILIES=('sibling_blocked','guard_blocked','relevant_only','irrelevant','unknown')
CAPS=(4096,8192,12288,16384,32768,65536,131072)
POLICIES=('single','cold_source_frontier','reuse_source_frontier','cold_frontier_retry','reuse_frontier_retry')

def make(b,h,seed,f,n):
    if f=='unknown':
        w=h.Map({'a':'T','b':'T'},(h.Role('x','T','T',False),h.Role('h','T','T',False)),(h.Fact(f'other{seed}','scope','b','x','a','s'),));laws=(h.Law('L',('x',),'h'),);q=Query('a','h');truth=None
    else:w,laws,q=fixture(h,seed,n,seed%3,f,stable=bool(seed%2));truth=oracle_plans(w,laws,q,(),False)
    p,pc=caller_catalog_pin(b,w,laws,owner='owner',context='scope');return w,laws,q,p,pc,truth

def cold_stage(b,c,grant,kind):
    w,laws,q,p,_,_=c;issued=issue_law_catalog(b,w,laws,p,replace(CatalogBudget(),max_work_units=min(CatalogBudget().max_work_units,grant)));cw=issued.work_units
    if issued.catalog is None:return None,cw,0,0,issued.status
    if kind=='source':
        r=qualify_nested_sources_once(w,q,binding=b,catalog=issued.catalog,pin=p,laws=laws,total_work_units=grant-cw);return r,cw,r.work_units,0,r.status
    r=plan_nested_evidence(w,q,binding=b,catalog=issued.catalog,pin=p,laws=laws,total_work_units=grant-cw,mode='projected_shared_frontier',verify_frontier=True);return r,cw,r.source_work,r.work_units-r.source_work,r.status

def score_frontier(c,r):
    if r is None or not r.complete_frontier:return 0
    assert not r.execution_permitted and not r.write_permitted and not r.hkb_support_qualified
    if c[-1] is None:
        assert r.status=='unknown_questions_only' and not r.routes
        for q in r.questions:assert c[0].lookup(q.context,q.subject,q.predicate)==()
    else:assert r.frontier_independently_verified and normalized(r)==c[-1]
    return 1

def run_case(b,c,cap,p):
    w,laws,q,pin,pc,truth=c
    if pc>cap:return {'work':cap,'source_qualified':0,'frontier_qualified':0,'source_work':0,'catalog_work':0,'frontier_work':0,'reused_source':0,'stages':0,'unsafe':0,'_frontier':None,'_source':None}
    room=cap-pc;work=pc;cw=sw=fw=sr=fr=rs=stages=0;sf=None;ff=None
    offers=(EvidenceOffer('frontier',room),) if p=='single' else (EvidenceOffer('source' if 'source_frontier' in p else 'frontier',room//3),EvidenceOffer('frontier',room))
    if p.startswith('reuse'):
        r=plan_evidence_sequence(b,w,q,pin=pin,laws=laws,offers=offers,total_work_units=room);work+=r.work_units
        for a in r.stages:
            stages+=1;cw+=a.catalog_work;sw+=a.source_work;fw+=a.frontier_work;rs+=int(a.reused_source)
            if a.source is not None:
                assert a.source.complete_negative_diagnostics and a.source.final_current_pin_verified;sr=1;sf=a.source
            if a.frontier is not None:fr=score_frontier(c,a.frontier);ff=a.frontier
    else:
        for o in offers:
            grant=min(o.budget,cap-work);r,costc,costs,costf,status=cold_stage(b,c,grant,o.kind);used=costc+costs+costf;assert used<=grant
            work+=used;cw+=costc;sw+=costs;fw+=costf;stages+=1
            if o.kind=='source' and r is not None and r.complete_negative_diagnostics and r.final_current_pin_verified:sr=1;sf=r
            if o.kind=='frontier' and r is not None and score_frontier(c,r):fr=1;ff=r;break
            if status in ('refused','stale','conflict'):break
    assert work<=cap and work==pc+cw+sw+fw
    return {'work':work,'source_qualified':sr,'frontier_qualified':fr,'source_work':sw,'catalog_work':cw,'frontier_work':fw,'reused_source':rs,'stages':stages,'unsafe':0,'_frontier':ff,'_source':sf}

def panel(b,h,seeds,sizes):
    rows=[];parity=Counter()
    for seed in seeds:
        for f in FAMILIES:
            for n in sizes:
                c=make(b,h,seed,f,n);version=c[0].version
                for cap in CAPS:
                    arms={p:run_case(b,c,cap,p) for p in POLICIES}
                    for p in ('source_frontier','frontier_retry'):
                        a=arms['cold_'+p];z=arms['reuse_'+p]
                        if a['frontier_qualified'] and z['frontier_qualified']:
                            x,y=a['_frontier'],z['_frontier'];assert x.routes==y.routes and x.nodes==y.nodes and x.questions==y.questions;parity[p+'_frontier_parity']+=1
                        if a['source_qualified'] and z['source_qualified']:
                            assert a['_source'].diagnostic==z['_source'].diagnostic;parity[p+'_source_parity']+=1
                    for x in arms.values():x.pop('_frontier');x.pop('_source')
                    assert version==c[0].version;rows.append((seed,f,n,cap,arms))
    def summary(rr):return {p:{k:sum(r[4][p][k] for r in rr) for k in ('work','source_qualified','frontier_qualified','source_work','catalog_work','frontier_work','reused_source','stages','unsafe')}|{'queries':len(rr)} for p in POLICIES}
    regress={}
    for p in ('source_frontier','frontier_retry'):
        g={}
        for seed,f,n,cap,a in rows:
            for k in ('owner:'+str(seed),'family:'+f,'n:'+str(n),'cap:'+str(cap)):
                z=g.setdefault(k,[0]*4)
                for j,metric in enumerate(('source_qualified','frontier_qualified')):z[j*2]+=a['cold_'+p][metric];z[j*2+1]+=a['reuse_'+p][metric]
        regress[p]={k:v for k,v in g.items() if any(v[j+1]<v[j] for j in (0,2))}
    return {'summary':summary(rows),'parity':dict(parity),'regressions':regress,'by_cap':{str(c):summary([r for r in rows if r[3]==c]) for c in CAPS},'by_family':{f:summary([r for r in rows if r[1]==f]) for f in FAMILIES},'seeds':tuple(seeds),'sizes':sizes}

def run(h):
    b=bind_hkb_read(h.read);a=panel(b,h,range(371101,371105),(1,4));c=panel(b,h,range(372201,372204),(2,6))
    return {'source_sha256':sha256(Path(__file__).with_name('evidence_source_sequence.py').read_bytes()).hexdigest(),'primary':a,'confirmation':c,'scope':'actual pinned HKB same-current fully qualified source reuse only; independent final evidence frontier; no external observation/contact or support claim'}
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--output');a=p.parse_args();d=run(load_core(a.hkb_core));out=json.dumps(d,indent=2,sort_keys=True)
    if a.output:Path(a.output).write_text(out+'\n')
    print(out)
