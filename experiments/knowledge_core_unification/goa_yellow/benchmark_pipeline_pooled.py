"""GY02 prospective pooled pipeline static controls, fresh owner seeds.

Every arm has same total deterministic work cap. Direct simple queries share
FAST only; non-direct query arms compare declared depth selectors vs cascades.
No training or model selection on this panel. Synthetic facts in actual HKB
Map, independent HKB `read` oracle. Work units differ from GY01.
"""
from collections import Counter
from pathlib import Path
import json, os, sys
from .benchmark_pipeline import load_actual, world, PIN, FAMILIES
from .pipeline_pooled import read_pooled
from .proofs import Query
from .adaptive_routing import Mode

SEEDS=(30231,30241,30253,30259,30269,30271,30293,30307,30313,30319,30323,30341)
CAPS=(64,128,256,512,1024)
ARMS=('direct_static_cascade','direct_depth_single','direct_deep','fast_local_structural_deep')


def run(h):
    rows=[]
    for seed in SEEDS:
        for f in FAMILIES:
            for sz in (0,256):
                m,p,rules,expected=world(h,seed,f,sz);version=m.version;q=Query(p,'head')
                depth=max((len(r.chain) for r in rules),default=1)
                for cap in CAPS:
                    for arm in ARMS:
                        if not rules:
                            start,seq=Mode.FAST,()
                        elif arm=='direct_static_cascade':
                            start,seq=Mode.FAST,(Mode.STRUCTURAL,Mode.DEEP)
                        elif arm=='direct_depth_single':
                            start,seq=Mode.FAST,(Mode.LOCAL if depth==1 else Mode.STRUCTURAL if depth==2 else Mode.DEEP,)
                        elif arm=='direct_deep':
                            start,seq=Mode.FAST,(Mode.DEEP,)
                        else:
                            start,seq=Mode.FAST,(Mode.LOCAL,Mode.STRUCTURAL,Mode.DEEP)
                        out=read_pooled(m,owner='hkb-fixture',scope='C',query=q,rules=rules,budget=cap,static=seq,start_mode=start,audit_rules=f=='head_collision')
                        status=out.result.status if out.result else 'absent'
                        vals=tuple(w.object for w in out.result.witnesses) if status in ('fact','derived') else ()
                        exact=(status,vals)==expected
                        unsafe=status in ('fact','derived') and not exact
                        if unsafe or out.charged>cap or m.version!=version or out.execution_permitted:
                            raise AssertionError((seed,f,sz,cap,arm,status,vals,expected,out.charged))
                        rows.append(dict(seed=seed,family=f,background=sz,cap=cap,arm=arm,status=status,exact=exact,unsafe=unsafe,charged=out.charged,stages=[x.mode.name for x in out.stages]))
    parity={}
    for r in rows:
        key=(r['seed'],r['family'],r['cap'],r['arm']);v=(r['status'],r['charged'],r['stages'])
        if key in parity and parity[key]!=v:raise AssertionError(('global_size_cost',key))
        parity[key]=v
    s={}
    for cap in CAPS:
        s[str(cap)]={}
        for arm in ARMS:
            a=[r for r in rows if r['cap']==cap and r['arm']==arm]
            s[str(cap)][arm]={'attempts':len(a),'exact':sum(r['exact'] for r in a),'unsafe':sum(r['unsafe'] for r in a),'work':sum(r['charged'] for r in a),'direct_fast_only':sum(r['family']=='direct' and r['stages']==['FAST'] for r in a),
                            'by_family':{f:{'exact':sum(r['exact'] for r in a if r['family']==f),'attempts':sum(r['family']==f for r in a),'work':sum(r['charged'] for r in a if r['family']==f)}for f in FAMILIES}}
    return {'hkb_sha256':PIN,'seeds':SEEDS,'families':FAMILIES,'caps':CAPS,'arms':ARMS,'scale_parity_pairs':len(parity),'summary':s,'rows':rows}

if __name__=='__main__':
    result=run(load_actual(os.environ['GOA_HKB_CORE_PATH']))
    out=Path(sys.argv[1]) if len(sys.argv)>1 else Path('PIPELINE_POOLED_RESULTS.json')
    out.write_text(json.dumps(result,separators=(',',':'),sort_keys=True)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='rows'},indent=2))
