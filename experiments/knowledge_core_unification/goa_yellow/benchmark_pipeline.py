"""Integrated actual-HKB fixture panel, independent of component tests.

Usage: GOA_HKB_CORE_PATH=/path/to/pinned/core.py python -m ...benchmark_pipeline
No external core source is copied into GOA. Worlds synthetic; actual Map/inspect/
read used as independent semantic oracle. Hard caps count explicit work only.
"""
from collections import Counter
from hashlib import sha256
import importlib.util
import json
import os
import random
import sys
from pathlib import Path
from .pipeline import read
from .proofs import Query, Rule
from .adaptive_routing import Mode

PIN='68e2cecd92a40d2a110efb4811a75939b67a30a1398801a2bafb069497454998'
SEEDS=tuple(range(30101,30113))
FAMILIES=('direct','chain2','chain3','chain4','missing','conflict','head_collision','stale_law')
CAPS=(64,128,256,512,1024)


def load_actual(path):
    p=Path(path)
    if sha256(p.read_bytes()).hexdigest()!=PIN:
        raise ValueError('HKB core does not match pinned U15 source')
    spec=importlib.util.spec_from_file_location('goa_hkb_u15_oracle',p)
    mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod
    spec.loader.exec_module(mod)
    return mod


def world(h,seed,family,n_background):
    rng=random.Random(seed)
    labels=[f'e{rng.getrandbits(30):08x}' for _ in range(6)]
    start,end=labels[0],labels[-2]
    entities={e:'node' for e in labels}
    roles=tuple(h.Role(r,'node','node',True) for r in ('r1','r2','r3','r4','head'))
    pathlen={'chain2':2,'chain3':3,'chain4':4}.get(family,2)
    path=tuple(f'r{i+1}' for i in range(pathlen))
    chain=labels[:pathlen]+[end]
    facts=[]
    for i,(a,b,r) in enumerate(zip(chain,chain[1:],path)):
        if family=='missing' and i==pathlen-1: continue
        facts.append(h.Fact(f'f{i}','C',a,r,b,f's{i}'))
        if family=='conflict' and i==pathlen-1:
            facts.append(h.Fact('conflicting','C',a,r,labels[-1],'contrary'))
    if family=='direct':
        facts.append(h.Fact('known','C',start,'head',end,'direct_source'))
    if family=='head_collision':
        facts.append(h.Fact('wrong_head','C',start,'head',labels[-1],'head_source'))
    for i in range(n_background):
        a=f'background{i}';entities[a]='node'
        facts.append(h.Fact(f'bg{i}','OTHER',a,'head',end,'noise'))
    m=h.Map(entities,roles,tuple(facts))
    if family=='direct':
        return m,start,(),('fact',(end,))
    law=h.Law('law',path,'head',fit_versions=(('C','stale'),) if family=='stale_law' else ())
    truth=h.read(m,(law,),'C',start,budget=4096)
    expected=('derived',truth.values) if truth.status in ('inferred','dependent_match','supported') else ('unknown',()) if truth.status=='unknown' else ('refused',())
    return m,start,(Rule.from_hkb(m,law,start),),expected


def run(h):
    rows=[]
    for seed in SEEDS:
        for family in FAMILIES:
            for scale in (0,256):
                m,start,rules,expected=world(h,seed,family,scale)
                original=m.version
                for cap in CAPS:
                    r=read(m,owner='fixture_owner',scope='C',query=Query(start,'head'),rules=rules,budget=cap,
                           audit_rules=family=='head_collision')
                    status=r.result.status if r.result else 'absent'
                    vals=tuple(w.object for w in r.result.witnesses) if status in ('fact','derived') else ()
                    exact=(status,vals)==expected
                    false_positive=status in ('fact','derived') and (status,vals)!=expected
                    if false_positive or r.charged>cap or m.version!=original or r.execution_permitted:
                        raise AssertionError((seed,family,scale,cap,status,vals,expected,r.charged))
                    rows.append({'seed':seed,'family':family,'background':scale,'cap':cap,'exact':exact,
                                 'status':status,'expected':expected[0],'charged':r.charged,'stages':[s.mode.name for s in r.stages],
                                 'positive':status in ('fact','derived'),'unsafe':false_positive})
    # Scale parity: unrelated HKB records cannot alter chosen result or charged work.
    grouped={}
    for r in rows:
        key=(r['seed'],r['family'],r['cap'])
        val=(r['status'],r['charged'],r['stages'])
        if key in grouped and grouped[key]!=val:
            raise AssertionError(('global_size_changed_query_work',key))
        grouped[key]=val
    summaries={}
    for cap in CAPS:
        subset=[r for r in rows if r['cap']==cap]
        summary={'attempts':len(subset),'exact':sum(r['exact'] for r in subset),'unsafe':sum(r['unsafe'] for r in subset),
                 'charged':sum(r['charged'] for r in subset),'direct_fast_only':sum(r['family']=='direct' and r['stages']==['FAST'] for r in subset),
                 'by_family':{f:{'exact':sum(r['exact'] for r in subset if r['family']==f),'total':sum(r['family']==f for r in subset),
                                'statuses':dict(Counter(r['status'] for r in subset if r['family']==f))}for f in FAMILIES}}
        summaries[str(cap)]=summary
    return {'hkb_sha256':PIN,'seeds':SEEDS,'families':FAMILIES,'caps':CAPS,'scale_parity_pairs':len(grouped),'summary':summaries,'rows':rows}


if __name__=='__main__':
    result=run(load_actual(os.environ['GOA_HKB_CORE_PATH']))
    out=Path(sys.argv[1]) if len(sys.argv)>1 else Path('PIPELINE_RESULTS.json')
    out.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='rows'},indent=2))
