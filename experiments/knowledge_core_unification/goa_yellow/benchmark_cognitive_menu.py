"""Fresh actual HKB maps, same query cap; metered audit vs old shape reserve.

No learned policy or hidden oracle features. Independent brute subsets for
small graphs, actual witness audit for larger (no global oracle claim).
Synthetic typed facts; measured units are logical accounting not walltime.
"""
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import json, os, random, sys
from .benchmark_pipeline import load_actual, PIN
from .cognitive_menu import dispatch, GraphIntent
from .extraction import GraphRequest

SEEDS=(34123,34127,34129,34141,34147,34157,34159,34171,34183)
SIZES=(6,12,24,48)
CAPS=(512,2048,8192,32768)
OPS=(('maximum_compatibility','static_color'),('maximum_compatibility','independent_certificate'),('maximal_compatibility','pivot'),('kplex_hypothesis','pruned'),('quasiclique_hypothesis','pruned'))


def fixture(h,seed,n):
    rng=random.Random(seed*107+n);family=seed%3
    roles=tuple(h.Role('r'+str(i),'entity','entity',i!=3) for i in range(4))
    entities={'p':'entity'};facts=[]
    for i in range(n):
        obj='o'+str(rng.randrange(max(2,n//(6 if family==0 else 3))))
        entities[obj]='entity'
        # Fragmented shared source (family 0), mixed functional clashes (1),
        # common-source co-observations (2), all current typed positive rows.
        source='s'+str(rng.randrange(max(1,n//(2 if family==0 else 6 if family==1 else n))))
        facts.append(h.Fact(f'f{i:03d}','ctx','p','r'+str(i%4),obj,source))
    w=h.Map(entities,roles,tuple(facts))
    req=GraphRequest('fixture',w.version,'ctx',tuple(r.name for r in roles),1,subjects=('p',),expected_scope_version=w.scope_versions['ctx'])
    return w,req


def oracle(g,purpose):
    n=g.size
    if n>12:return None
    eligible=[]
    for m in range(1<<n):
        ids=tuple(i for i in range(n) if m>>i&1);s=len(ids)
        if any(g.forbidden[i]&m for i in ids):continue
        need=max(0,s-3) if purpose=='kplex_hypothesis' else (2*(s-1)+2)//3 if purpose=='quasiclique_hypothesis' else s-1
        if all((g.rows[i]&m).bit_count()>=need for i in ids):eligible.append(m)
    if purpose=='maximal_compatibility':
        return {tuple(g.ids[i] for i in range(n) if m>>i&1) for m in eligible if not any(m!=q and m&q==m for q in eligible)}
    return max(m.bit_count() for m in eligible)


def run(h):
    rows=[]
    for seed in SEEDS:
        for n in SIZES:
            w,req=fixture(h,seed,n);before=w.version;truth={}
            for cap in CAPS:
                for purpose,solver in OPS:
                    for mode in ('legacy_shape','metered'):
                        intent=GraphIntent(req,purpose,solver,output_limit=8)
                        r=dispatch(w,intent,budget=cap,audit_mode=mode,build_mode='legacy_shape')
                        if r.charged>cap or w.version!=before or r.execution_permitted:
                            raise AssertionError('cap or authority violation')
                        emitted=r.status in ('compatibility_witness','hypothesis')
                        complete=False;size=0;count=0;exact=None
                        if emitted:
                            assert r.pair_evidence.complete and r.view_verification.ok
                            if mode=='metered':assert r.audit_receipt.ok
                            g=r.pair_evidence.graph
                            if purpose=='maximal_compatibility':
                                result=r.result;complete=result.complete;count=len(result.witnesses)
                                if n<=12:
                                    if purpose not in truth:truth[purpose]=oracle(g,purpose)
                                    if not set(result.witnesses)<=truth[purpose]:raise AssertionError('invalid minimal oracle witness')
                                    exact=set(result.witnesses)==truth[purpose]
                                    if complete and not exact:raise AssertionError('false complete enumeration')
                            else:
                                result=r.result.search if hasattr(r.result,'search') else r.result
                                size=len(result.witness);complete=result.complete
                                if n<=12:
                                    if purpose not in truth:truth[purpose]=oracle(g,purpose)
                                    exact=size==truth[purpose]
                                    if (complete or r.independently_certified) and not exact:raise AssertionError('wrong optimum')
                            if purpose.endswith('_hypothesis') and (r.status!='hypothesis' or r.independently_certified):raise AssertionError('hypothesis promotion')
                        rows.append({'seed':seed,'n':n,'cap':cap,'purpose':purpose,'solver':solver,'audit':mode,'emitted':emitted,'complete':complete,'size':size,'count':count,'exact':exact,'certified':r.independently_certified,'work':r.charged,'audit_work':r.work.witness_audit_work if r.work else 0,'audit_reserved':r.work.witness_audit_reserved if r.work else 0,'reason':r.reason})
    groups=defaultdict(list)
    for r in rows:groups[(r['cap'],r['purpose'],r['solver'],r['audit'])].append(r)
    out=[]
    for (cap,purpose,solver,mode),a in sorted(groups.items()):
        out.append(dict(cap=cap,purpose=purpose,solver=solver,audit=mode,attempts=len(a),emitted=sum(r['emitted'] for r in a),complete=sum(r['complete'] for r in a),certified=sum(r['certified'] for r in a),total_work=sum(r['work'] for r in a),audit_work=sum(r['audit_work'] for r in a),witness_sum=sum(r['size'] for r in a),enumeration_sum=sum(r['count'] for r in a)))
    return {'hkb_sha256':PIN,'seeds':SEEDS,'sizes':SIZES,'caps':CAPS,'ops':OPS,'rows':rows,'summary':out,'unsafe':0}

if __name__=='__main__':
    r=run(load_actual(os.environ['GOA_HKB_CORE_PATH']))
    p=Path(sys.argv[1]) if len(sys.argv)>1 else Path('COGNITIVE_MENU_RESULTS.json')
    p.write_text(json.dumps(r,separators=(',',':'),sort_keys=True)+'\n')
    print(json.dumps({k:v for k,v in r.items() if k!='rows'},indent=2))
