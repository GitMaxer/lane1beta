"""Fresh actual HKB explicit source/typed repair-perspective sensitivity."""
import argparse,json,random
from itertools import product
from collections import defaultdict,Counter
from pathlib import Path
from statistics import median
from .benchmark_proofs_hkb import load_core,OWNER
from .benchmark_repair_reasoning import small_fixture,named,scale_fixture,oracle,FULL,S
from .benchmark_repair_transfer import fixture as transfer_fixture
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin
from .repair_reasoning import Choice
from .repair_perspective import (PerspectiveHypothesis,SourceRequirement,SlotRef,
                                 certified_perspective,certified_filter_control)


def oracle_hypothesis(w,h):
    """Independent actual observed source resolution, no label extrapolation."""
    required={};fixed={};issues=[]
    def apply(key,values,kind):
        role=w.schema[key[1]]
        if not values:issues.append('unobserved_source' if kind=='source' else 'unobserved_value');return
        if role.functional:
            if len(values)>1:issues.append('contradictory_source');return
            v=next(iter(values))
            if key in required and required[key]!=v:issues.append('incompatible_requirements')
            else:required[key]=v
    for c in h.choices:
        k=c.subject,c.predicate;values={f.obj for f in w.lookup(h.pin.context,*k) if f.obj==c.object};apply(k,values,'typed')
    for r in h.sources:
        for s in r.slots:
            k=s.subject,s.predicate;values={f.obj for f in w.lookup(h.pin.context,*k) if f.source==r.source};apply(k,values,'source')
    if 'contradictory_source' in issues:return 'contradictory_source',{}
    if 'incompatible_requirements' in issues:return 'empty_hypothesis',{}
    if 'unobserved_source' in issues:return 'unobserved_source',{}
    if 'unobserved_value' in issues:return 'unobserved_value',{}
    for k,v in required.items():
        if len({f.obj for f in w.lookup(h.pin.context,*k)})>1:fixed[k]=v
    return 'admissible',fixed

def expected(w,q,laws,h):
    status,fixed=oracle_hypothesis(w,h)
    if status!='admissible':return status,(),(),fixed,[]
    o=oracle(w,q,laws)
    if o is None:return 'refused',(),(),fixed,[]
    compatible=[];union=set();inter=None;bad=False
    for ass,s,vals in o[3]:
        if any(k in ass and ass[k]!=v for k,v in fixed.items()):continue
        ass=dict(ass)|fixed;compatible.append((ass,s,vals));union.update(vals);inter=vals.copy() if inter is None else inter&vals;bad|=s=='derived_conflict'
    assert compatible
    inv=() if bad else tuple(sorted(inter or ()));alt=tuple(sorted(union-set(inv)));status='repair_conflict_hypothesis' if bad else 'invariant_conditional' if inv else 'alternatives' if alt else 'unknown'
    return status,inv,alt,fixed,compatible

def compare(x,exp):
    if exp[0] in ('contradictory_source','empty_hypothesis','unobserved_source','unobserved_value'):return x.complete and not x.admissible and x.status==exp[0] and x.result.analysis is None
    if exp[0]=='refused':return not x.complete and x.status=='refused'
    if not x.complete or not x.admissible:return False
    r=x.result.analysis
    if (r.status,r.invariant,r.alternatives)!=exp[:3] or {(c.subject,c.predicate):c.object for c in r.fixed_choices}!=exp[3]:return False
    for ass,status,values in exp[4]:
        matches=[c for c in r.cases if all(ass.get((x.subject,x.predicate))==x.object for x in c.choices)]
        if len(matches)!=1 or matches[0].status!=status or {v for v,_ in matches[0].values}!=values:return False
    return True

def compare_filter(x,exp):
    if exp[0] in ('contradictory_source','empty_hypothesis','unobserved_source','unobserved_value'):return x.complete and not x.admissible and x.status==exp[0]
    if exp[0]=='refused':return not x.complete and x.status=='refused'
    return x.complete and x.admissible and (x.status,x.invariant,x.alternatives)==exp[:3]

def random_hypothesis(w,pin,seed):
    rng=random.Random(seed);groups=defaultdict(list)
    for f in w.facts:
        if f.scope==S:groups[f.subject,f.role].append(f)
    keys=sorted(groups);functional=[k for k in keys if w.schema[k[1]].functional and len({f.obj for f in groups[k]})>1]
    if not keys:return PerspectiveHypothesis(pin,(Choice('a','p','b'),))
    k=rng.choice(functional or keys);row=rng.choice(groups[k]);mode=seed%7
    if mode==0:return PerspectiveHypothesis(pin,(Choice(*k,row.obj),))
    if mode==1:return PerspectiveHypothesis(pin,sources=(SourceRequirement(row.source,(SlotRef(*k),)),))
    if mode==2:
        ss=[kk for kk in keys if any(f.source==row.source for f in groups[kk])];rng.shuffle(ss);ss=ss[:min(3,len(ss))];return PerspectiveHypothesis(pin,sources=(SourceRequirement(row.source,tuple(SlotRef(*kk) for kk in ss)),))
    if mode==3:return PerspectiveHypothesis(pin,sources=(SourceRequirement('absent_source',(SlotRef(*k),)),))
    if mode==4:
        other=next((f.obj for f in groups[k] if f.obj!=row.obj),None)
        if other is not None:return PerspectiveHypothesis(pin,(Choice(*k,row.obj),Choice(*k,other)))
        return PerspectiveHypothesis(pin,(Choice(*k,row.obj),))
    if mode==5:return PerspectiveHypothesis(pin,(Choice(*k,row.obj),),(SourceRequirement(row.source,(SlotRef(*k),)),))
    missing=next((v for v,t in w.entities.items() if t==w.schema[k[1]].target and v not in {f.obj for f in groups[k]}),None)
    return PerspectiveHypothesis(pin,(Choice(*k,missing or row.obj),))

def run(core):
    b=bind_hkb_read(core.read);errors=[];small=[];caps=(2048,8192,32768,131072,524288,1000000);wins={str(c):Counter() for c in caps}
    for seed in range(83000,83160):
        w,q,laws=small_fixture(core,seed);p,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=S);h=random_hypothesis(w,p,seed+7);exp=expected(w,q,laws,h)
        a=certified_perspective(b,w,p,q,laws,h,budget=FULL,total_work_units=FULL.max_work_units);c=certified_filter_control(b,w,p,q,laws,h,budget=FULL,total_work_units=FULL.max_work_units)
        if not compare(a,exp) or not compare_filter(c,exp):errors.append((seed,a.status,a.reason,c.status,c.reason,exp[:3]))
        small.append({'seed':seed,'status':exp[0],'conditioned_work':a.work,'filter_work':c.work,'admissible':a.admissible,'fixed':len(exp[3]),'conditional_repairs':a.result.analysis.repair_assignments if a.complete and a.admissible else 0,'unconditioned_repairs':c.unconditioned.repair_assignments if c.unconditioned is not None else 0})
    scale=[]
    for depth,variant,amount in product((4,6,8),('prefix','suffix','branch_missing','source_duplicate'),('one','half','all')):
        w,q,laws=scale_fixture(core,depth,variant);p,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=S);n=1 if amount=='one' else depth//2 if amount=='half' else depth;slots=tuple(SlotRef(f'x{i}','p') for i in range(n));h=PerspectiveHypothesis(p,sources=(SourceRequirement('a',slots),));exp=expected(w,q,laws,h);row={'depth':depth,'variant':variant,'amount':amount,'fixed':len(exp[3]),'expected_status':exp[0]}
        for mode,fn,cmp in [('conditioned',certified_perspective,compare),('filter',certified_filter_control,compare_filter)]:
            x=fn(b,w,p,q,laws,h,budget=FULL,total_work_units=FULL.max_work_units);row[mode]={'work':x.work,'complete':x.complete,'status':x.status}
            if x.complete and not cmp(x,exp):errors.append((row,'full_mismatch',mode))
            if x.complete and mode=='conditioned':row[mode]['repairs']=x.result.analysis.repair_assignments if x.admissible else 0;row[mode]['cases']=len(x.result.analysis.cases) if x.admissible else 0
            if x.complete and mode=='filter':row[mode]['unconditioned_repairs']=x.unconditioned.repair_assignments if x.unconditioned else 0;row[mode]['compatible_cases']=x.compatible_cases
            for cap in caps:
                r=fn(b,w,p,q,laws,h,budget=FULL,total_work_units=cap)
                if r.complete:
                    wins[str(cap)][mode]+=1
                    if not cmp(r,exp):errors.append((row,cap,'cap_mismatch'))
                elif mode=='conditioned' and r.result is not None:errors.append((row,cap,'partial_conditioned'))
                assert r.work<=cap
        scale.append(row)
    # Fresh correlated competing/guarded laws, using explicit typed slots and
    # guard source restrictions, independently different from sequential panel.
    transfer=[]
    for i,(depth,variant,rep) in enumerate(product((4,6,8),('convergent','branching','guarded','derived_clash'),(0,1))):
        w,q,laws=transfer_fixture(core,depth,variant,97000+i*19+rep);p,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=S);choices=tuple(Choice(f'x{i}','p',f'{"b" if (i+rep)%2 else "c"}{i}') for i in range(depth//2));sources=(SourceRequirement('yesgrp' if rep==0 else 'nogrp',(SlotRef('x0','g'),)),) if variant=='guarded' else ();h=PerspectiveHypothesis(p,choices,sources);exp=expected(w,q,laws,h)
        a=certified_perspective(b,w,p,q,laws,h,budget=FULL,total_work_units=FULL.max_work_units);c=certified_filter_control(b,w,p,q,laws,h,budget=FULL,total_work_units=FULL.max_work_units)
        if not a.complete or not compare(a,exp) or c.complete and not compare_filter(c,exp):errors.append((depth,variant,rep,a.reason,c.reason,exp[:3]))
        transfer.append({'depth':depth,'variant':variant,'rep':rep,'status':exp[0],'conditioned_work':a.work,'conditioned_complete':a.complete,'filter_work':c.work,'filter_complete':c.complete})
    return {'fresh_small_cases':len(small),'scale_cases':len(scale),'fresh_correlated_transfer':len(transfer),'small':small,'scale':scale,'transfer':transfer,'equal_pooled_certified_caps':wins,'errors':errors}

def main():
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--out',required=True);a=p.parse_args();r=run(load_core(a.hkb_core));Path(a.out).write_text(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r.items() if k not in ('small','scale','transfer')},indent=2));assert not r['errors']
if __name__=='__main__':main()
