"""Fresh actual HKB graph menu: explicit selected constructor vs compact grouping.

Both routes independently verify current slot closure and final witness; the
compact group additionally verifies its independent exact grouping certificate.
Identical declared total caps. Pair vs group accounting granularity differs;
not a CPU speed or native claim.
"""
from collections import defaultdict
from pathlib import Path
import json,os,random,sys
from .benchmark_pipeline import load_actual,PIN
from .cognitive_menu import dispatch,GraphIntent
from .extraction import GraphRequest
KINDS=('dense_coobserved','functional_forbidden','sparse_sources')
SEEDS=(36109,36131,36137)
SIZES=(24,64,128)
CAPS=(8192,32768,131072,524288)
OPS=('static_color','independent_certificate')

def fixture(h,kind,seed,n):
    rng=random.Random(seed*107+n);roles=(h.Role('rel','T','T',kind=='functional_forbidden'),)
    entities={'p':'T',**{f'o{i}':'T' for i in range(n)}}
    facts=[]
    for i in range(n):
        source='source0' if kind=='dense_coobserved' else 's'+str(i) if kind=='sparse_sources' else 's'+str(rng.randrange(4))
        obj=f'o{i}' if kind!='functional_forbidden' else f'o{rng.randrange(max(2,n//4))}'
        facts.append(h.Fact(f'f{i:03d}','ctx','p','rel',obj,source))
    w=h.Map(entities,roles,tuple(facts));q=GraphRequest('owner',w.version,'ctx',('rel',),subjects=('p',),expected_scope_version=w.scope_versions['ctx'])
    return w,q

def run(h):
    rows=[];parity=0
    for k in KINDS:
        for seed in SEEDS:
            for n in SIZES:
                w,q=fixture(h,k,seed,n);version=w.version
                for cap in CAPS:
                    for solver in OPS:
                        prior=None
                        for build in ('selected','grouped'):
                            r=dispatch(w,GraphIntent(q,solver=solver),budget=cap,build_mode=build)
                            if r.charged>cap or r.execution_permitted or w.version!=version:raise AssertionError('unsafe scope/cap')
                            emitted=r.status=='compatibility_witness';complete=False;size=0
                            if emitted:
                                assert r.audit_receipt.ok and r.view_verification.ok
                                if build=='grouped':assert r.group_audit_receipt.ok and r.view_verification.ok
                                s=r.result.search;complete=s.complete;size=len(s.witness)
                                if k=='dense_coobserved' and (complete or r.independently_certified) and size!=n:raise AssertionError('wrong known clique')
                                if k=='sparse_sources' and (complete or r.independently_certified) and size!=1:raise AssertionError('wrong isolated clique')
                            if r.pair_evidence is not None and r.pair_evidence.graph is not None:
                                g=r.pair_evidence.graph; current=(g.ids,g.rows,g.forbidden)
                                if prior is not None:
                                    assert current==prior;parity+=1
                                prior=current
                            rows.append(dict(kind=k,seed=seed,n=n,cap=cap,solver=solver,build=build,emitted=emitted,complete=complete,cert=r.independently_certified,witness=size,work=r.charged,group=r.work.grouping_work if r.work else 0,group_audit=r.work.group_verification_work if r.work else 0,build_work=r.work.graph_build_work if r.work else 0,reason=r.reason))
    g=defaultdict(list)
    for r in rows:g[(r['kind'],r['cap'],r['build'])].append(r)
    summary=[dict(kind=k,cap=c,build=b,attempts=len(a),emitted=sum(r['emitted'] for r in a),complete=sum(r['complete'] for r in a),cert=sum(r['cert'] for r in a),work=sum(r['work'] for r in a),witness_sum=sum(r['witness'] for r in a))for (k,c,b),a in sorted(g.items())]
    return dict(hkb_sha256=PIN,seeds=SEEDS,kinds=KINDS,sizes=SIZES,caps=CAPS,ops=OPS,rows=rows,summary=summary,mask_parity=parity,unsafe=0)

if __name__=='__main__':
    r=run(load_actual(os.environ['GOA_HKB_CORE_PATH']));p=Path(sys.argv[1]) if len(sys.argv)>1 else Path('GROUPED_MENU_RESULTS.json');p.write_text(json.dumps(r,separators=(',',':'),sort_keys=True)+'\n');print(json.dumps({k:v for k,v in r.items() if k!='rows'},indent=2))
