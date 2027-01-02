"""Fresh actual U16 right-regular why-not baseline and attributed frontier."""
import argparse,json
from dataclasses import replace
from collections import Counter
from itertools import product
from pathlib import Path
from statistics import median
from .benchmark_proofs_hkb import load_core,OWNER
from .benchmark_recursive_reasoning import FULL,S
from .benchmark_regular_recursive import mixed
from .benchmark_regular_trie import fixture as sparse
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin
from .regular_recursive import regular_recursive,verify_regular
from .regular_why_not import explain_right_why_not,verify_right_why_not
from .benchmark_regular_why_not_oracle import raw_oracle,actual_causes,actual_inactive

def baseline(b,w,p,q,laws,cap,target):
    # Strong current static empty-slot census: complete certified current
    # right-linear result, exact complete captured current empty slot keys.
    # No cause attribution, no inference about new values.
    if cap<2:return False,cap,None,None
    r=regular_recursive(b,w,p,q,laws,budget=replace(FULL,max_work_units=min(FULL.max_work_units,cap-2)))
    used=2+r.work
    if not r.complete:return False,used,None,None
    v=verify_regular(b,w,laws,r,pin=p,query=q,budget=replace(FULL,max_work_units=min(FULL.max_work_units,cap-used)),capture_slots=True)
    used+=v.work
    if not v.ok or v.slot_signatures is None:return False,used,None,None
    n=1+len(r.values)+len(v.slot_signatures)
    if n>cap-used:return False,used,None,None
    used+=n;values={x.object for x in r.values}
    missing={(s.subject,s.predicate) for s in v.slot_signatures if not s.rows}
    if (target is None and values) or target in values:missing=set()
    return True,used,missing,values

def run(c):
    b=bind_hkb_read(c.read);rows=[];errors=[];caps=(2048,8192,32768,131072,524288);wins={str(x):Counter() for x in caps}
    cases=[('small',str(seed),*mixed(c,seed),False) for seed in range(120101,120181)]
    for i,(n,width,reg,ungrounded) in enumerate(product((36,96),(2,3,4),('shared','mixed','disjoint'),(False,True))):
        seed=1630100+i*50+(0 if ungrounded else 1)
        w,q,laws=sparse(c,n,width,reg,seed)
        cases.append((reg,f'{n}.{width}.{ungrounded}',w,q,laws,ungrounded))
    for group,label,w,q,laws,ungrounded in cases:
        role=w.schema[q.predicate];targets=sorted(x for x,k in w.entities.items() if k==role.target)
        target=None if ungrounded else targets[-1]
        expect,ina,vals,states=raw_oracle(w,q,laws)
        needs=(target is None and not vals) or (target is not None and target not in vals)
        base_keys={(x[0],x[1]) for x in expect} if needs else set()
        p,fee=caller_catalog_pin(b,w,laws,owner=OWNER,context=S)
        row=dict(group=group,label=label,target=target,needs_questions=needs,expected_values=len(vals),expected_states=len(states),expected_questions=len(base_keys),expected_causes=len(expect) if needs else 0,expected_inactive=len(ina) if needs else 0)
        def attempt(mode,cap):
            if cap<fee:return False,cap,None
            if mode=='baseline':
                complete,used,keys,vs=baseline(b,w,p,q,laws,cap-fee,target)
                if complete and (keys!=base_keys or vs!=vals):errors.append((group,label,cap,'baseline_oracle'))
                return complete,used+fee,None
            r=explain_right_why_not(b,w,p,q,laws,total_work_units=cap-fee,target=target,budget=FULL,shared=mode=='shared')
            if r.complete:
                if {v.object for v in r.closure.values}!=vals or {(q.subject,q.predicate) for q in r.questions}!=base_keys:errors.append((group,label,mode,cap,'result_oracle'))
                if actual_causes(r)!=(expect if needs else set()) or actual_inactive(r)!=(ina if needs else {}):errors.append((group,label,mode,cap,'cause_oracle'))
            elif r.questions or r.inactive_guards or r.closure is not None:errors.append((group,label,mode,cap,'partial_exposed'))
            assert r.work+fee<=cap
            return r.complete,r.work+fee,r
        for mode in ('baseline','static','shared'):
            ok,work,r=attempt(mode,FULL.max_work_units)
            row[mode]=dict(complete=ok,work=work)
            if r:
                row[mode].update(status=r.status,reason=r.reason,questions=len(r.questions),causes=sum(len(q.causes) for q in r.questions),attribution_work=r.attribution_work,independent_attribution_work=r.attribution_verification_work)
                if ok:
                    v=verify_right_why_not(b,w,p,q,laws,r,total_work_units=FULL.max_work_units,target=target,budget=FULL)
                    if not v.ok:errors.append((group,label,mode,'external_independent_verify',v.reason))
            for cap in caps:
                okay,used,_=attempt(mode,cap);assert used<=cap;wins[str(cap)][mode]+=int(okay)
        rows.append(row)
    summary={}
    for group in ('small','shared','mixed','disjoint'):
        same=[r for r in rows if r['group']==group];qrows=[r for r in same if r['needs_questions'] and r['shared']['complete'] and r['static']['complete']]
        summary[group]=dict(cases=len(same),why_not_paired=len(qrows),total_questions=sum(r['expected_questions'] for r in qrows),all_causes=sum(r['expected_causes'] for r in qrows),inactive_guards=sum(r['expected_inactive'] for r in qrows),shared_wins=sum(r['shared']['work']<r['static']['work'] for r in qrows),median_shared_ratio=median(r['shared']['work']/r['static']['work'] for r in qrows) if qrows else None,median_enriched_vs_baseline=median(r['shared']['work']/r['baseline']['work'] for r in qrows) if qrows else None,work={m:sum(r[m]['work'] for r in same) for m in ('baseline','static','shared')},complete={m:sum(r[m]['complete'] for r in same) for m in ('baseline','static','shared')})
    return dict(rows=rows,summary=summary,equal_caps=wins,errors=errors)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--out',required=True);a=p.parse_args();d=run(load_core(a.hkb_core));Path(a.out).write_text(json.dumps(d,indent=2));print(json.dumps({k:v for k,v in d.items() if k!='rows'},indent=2));assert not d['errors']
