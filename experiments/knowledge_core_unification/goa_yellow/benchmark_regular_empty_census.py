"""Actual public-default census parity on frozen why-not benchmark cases."""
import argparse,json
from pathlib import Path
from statistics import median
from collections import Counter
from itertools import product
from .benchmark_proofs_hkb import load_core,OWNER
from .benchmark_recursive_reasoning import FULL,S
from .benchmark_regular_recursive import mixed
from .benchmark_regular_trie import fixture as sparse
from .benchmark_regular_why_not_oracle import raw_oracle
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin
from .regular_empty_census import read_right_empty_census,verify_right_empty_census

def run(c,prior):
    b=bind_hkb_read(c.read);rows=[];errors=[];caps=(2048,8192,32768,131072,524288);wins=Counter()
    cases=[('small',str(seed),*mixed(c,seed),False) for seed in range(120101,120181)]
    for i,(n,width,reg,ungrounded) in enumerate(product((36,96),(2,3,4),('shared','mixed','disjoint'),(False,True))):
        seed=1630100+i*50+(0 if ungrounded else 1);w,q,laws=sparse(c,n,width,reg,seed)
        cases.append((reg,f'{n}.{width}.{ungrounded}',w,q,laws,ungrounded))
    old={(r['group'],r['label']):r for r in prior['rows']}
    for group,label,w,q,laws,ungrounded in cases:
        role=w.schema[q.predicate];targets=sorted(x for x,k in w.entities.items() if k==role.target)
        target=None if ungrounded else targets[-1]
        expect,_,values,_=raw_oracle(w,q,laws)
        needs=(target is None and not values) or (target is not None and target not in values)
        keys={(x[0],x[1]) for x in expect} if needs else set()
        pin,fee=caller_catalog_pin(b,w,laws,owner=OWNER,context=S)
        def read(cap):
            if cap<fee:return None,cap
            r=read_right_empty_census(b,w,pin,q,laws,total_work_units=cap-fee,target=target,budget=FULL)
            assert r.work+fee<=cap
            if r.complete:
                if {(z.subject,z.predicate) for z in r.questions}!=keys or {v.object for v in r.closure.values}!=values:errors.append((group,label,cap,'oracle'))
            elif r.questions or r.closure is not None:errors.append((group,label,cap,'partial_exposed'))
            return r,r.work+fee
        r,total=read(FULL.max_work_units)
        if not r.complete:errors.append((group,label,'full_budget_refusal'))
        else:
            v=verify_right_empty_census(b,w,pin,q,laws,r,total_work_units=FULL.max_work_units,target=target,budget=FULL)
            if not v.ok:errors.append((group,label,'external_verify',v.reason))
        row=dict(group=group,label=label,complete=r.complete,needs=needs,questions=len(r.questions),work=total,old_baseline_work=old[group,label]['baseline']['work'],enriched_static_work=old[group,label]['static']['work'],enriched_shared_work=old[group,label]['shared']['work'])
        rows.append(row)
        for cap in caps:
            rr,_=read(cap);wins[str(cap)]+=int(rr is not None and rr.complete)
    need=[r for r in rows if r['needs']]
    return dict(rows=rows,summary=dict(cases=len(rows),complete=sum(r['complete'] for r in rows),why_not_cases=len(need),questions=sum(r['questions'] for r in need),bare_always_cheaper_than_enriched=sum(r['work']<min(r['enriched_static_work'],r['enriched_shared_work']) for r in need),median_bare_ratio_to_enriched=median(r['work']/min(r['enriched_static_work'],r['enriched_shared_work']) for r in need),total_work=sum(r['work'] for r in rows),old_baseline_work=sum(r['old_baseline_work'] for r in rows),enriched_static_work=sum(r['enriched_static_work'] for r in rows),enriched_shared_work=sum(r['enriched_shared_work'] for r in rows)),equal_caps=wins,errors=errors)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--prior',required=True);p.add_argument('--out',required=True);a=p.parse_args();d=run(load_core(a.hkb_core),json.loads(Path(a.prior).read_text()));Path(a.out).write_text(json.dumps(d,indent=2));print(json.dumps({k:v for k,v in d.items() if k!='rows'},indent=2));assert not d['errors']
