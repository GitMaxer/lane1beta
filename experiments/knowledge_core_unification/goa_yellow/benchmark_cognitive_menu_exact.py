"""Fresh actual HKB accounting sensitivity: exact build vs legacy shape.

Both use the same metered independent solver audit. Old shape estimate is not
an exact operation count; results compare declared budgets, not CPU speed.
"""
from collections import defaultdict
from pathlib import Path
import json,os,sys
from .benchmark_pipeline import load_actual,PIN
from .benchmark_cognitive_menu import fixture,oracle
from .cognitive_menu import GraphIntent,dispatch
SEEDS=(34211,34213,34217,34231,34253,34259)
SIZES=(6,12,24,48)
CAPS=(512,2048,8192,32768)
OPS=(('maximum_compatibility','static_color'),('maximum_compatibility','independent_certificate'),('kplex_hypothesis','pruned'))

def run(h):
    rows=[]
    for seed in SEEDS:
        for n in SIZES:
            w,q=fixture(h,seed,n);version=w.version;truth={}
            for cap in CAPS:
                for purpose,solver in OPS:
                    for build in ('legacy_shape','exact'):
                        r=dispatch(w,GraphIntent(q,purpose,solver),budget=cap,audit_mode='metered',build_mode=build)
                        if r.execution_permitted or r.charged>cap or w.version!=version:raise AssertionError('unsafe scope/cap')
                        emitted=r.status in ('compatibility_witness','hypothesis');complete=False;size=0
                        if emitted:
                            search=r.result.search;complete=search.complete;size=len(search.witness)
                            assert r.audit_receipt.ok
                            if build=='exact':assert r.pair_evidence.build_receipt.ok
                            if n<=12:
                                if purpose not in truth:truth[purpose]=oracle(r.pair_evidence.graph,purpose)
                                if (complete or r.independently_certified) and size!=truth[purpose]:raise AssertionError('false max')
                        rows.append(dict(seed=seed,n=n,cap=cap,purpose=purpose,solver=solver,build=build,emitted=emitted,complete=complete,cert=r.independently_certified,witness=size,work=r.charged,build_work=r.work.graph_build_work if r.work else 0,reason=r.reason))
    groups=defaultdict(list)
    for r in rows:groups[(r['cap'],r['purpose'],r['solver'],r['build'])].append(r)
    summary=[]
    for (cap,purpose,solver,build),a in sorted(groups.items()):
        summary.append(dict(cap=cap,purpose=purpose,solver=solver,build=build,attempts=len(a),emitted=sum(r['emitted'] for r in a),complete=sum(r['complete'] for r in a),cert=sum(r['cert'] for r in a),work=sum(r['work'] for r in a),build_work=sum(r['build_work'] for r in a),witness_sum=sum(r['witness'] for r in a)))
    return dict(hkb_sha256=PIN,seeds=SEEDS,sizes=SIZES,caps=CAPS,ops=OPS,rows=rows,summary=summary,unsafe=0)

if __name__=='__main__':
    r=run(load_actual(os.environ['GOA_HKB_CORE_PATH']))
    p=Path(sys.argv[1]) if len(sys.argv)>1 else Path('COGNITIVE_EXACT_BUILD_RESULTS.json')
    p.write_text(json.dumps(r,separators=(',',':'),sort_keys=True)+'\n')
    print(json.dumps({k:v for k,v in r.items() if k!='rows'},indent=2))
