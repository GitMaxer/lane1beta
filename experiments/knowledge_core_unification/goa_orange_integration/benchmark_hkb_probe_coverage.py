"""G37 separate GOA probe-order replay using untouched pinned HKB-U14 checker.

Benchmark-only process-local policy hook, never a production HKB edit.
All paired worlds use original family/discovery, independent audits and
four-observation acceptance. No hidden target read before any lock.
"""
import argparse,json,sys
from pathlib import Path
from hashlib import sha256
from time import perf_counter
from .probe_coverage import coverage_order

REFERENCE='8cfbb195f8884e46a73074b7478d3adc4c03ca13'
PINS={
'hkb/sampling.py':'d2db326d10b45f0d2b76397ac0ef67b92da1dd7439b47a9bfe88111919c7bef1',
'hkb/offspring.py':'866310937d5cb41a452b74186cd59fe9472548415cd09486828f4c34a5e1dede',
'experiments/u14/policies.py':'c9b972ca42ac7ae590e9810e93d0cabae500c00739d13aab2602cd083949b9a4',
'experiments/u14/paired.py':'e95035886baa5c035ddaf918c1305b60a605100ab9ac0199cfdedc4863c57c43',
'experiments/u13/stress.py':'0baf9c52027e92930f9bd6e5070253de10a52380a3a8b7a50346f7317f449c8c',
'experiments/u13/worlds.py':'136b14c7e63479f3519a4c01c90ae3a63c5352a8bf9f618752cae04252b7b3b7'}

def run(reference):
    root=Path(reference).resolve()
    for path,want in PINS.items():
        if sha256((root/path).read_bytes()).hexdigest()!=want:raise ValueError('unexpected pinned HKB reference '+path)
    # This dedicated benchmark only imports external immutable reference
    # modules, never changes their files, and restores hook in finally.
    import experiments
    experiments.__path__.append(str(root/'experiments'))
    sys.path.insert(0,str(root))
    from hkb.offspring import discover_children
    from hkb import sampling
    from experiments.u13.stress import Shift
    from experiments.u13.worlds import World
    from experiments.u14.paired import outcome,aggregate
    import hkb.offspring as checked
    if not Path(sampling.__file__).resolve().is_relative_to(root)or not Path(checked.__file__).resolve().is_relative_to(root):raise ValueError('wrong HKB module origin')
    cases=('gaussian','ring','overlap','ramp','stable','after_probes','late','rare','noise')
    original=sampling._questions;old_policies=sampling.POLICIES;custom=('goa_facility','goa_stratified')
    paired={k:[]for k in cases};cost=[]
    for seed in range(14600,14612):
        for kind in cases:
            w=(Shift if kind in ('gaussian','ring','ramp','stable','after_probes')else World)(seed,kind)
            family=discover_children(w.archive(),mode='flexible');review=sampling.Review.audit(family,w.block(1),w.block(2));offer=w.block(3).sample
            arms={}
            for policy in (*old_policies,*custom):
                seen=[];meta={}
                def read(i):
                    if i in seen or len(seen)==4:raise ValueError('probe budget')
                    seen.append(i);return offer.outputs[i]
                def hook(values,eligible,baseline,read_fn,policy,seed,tolerance):
                    if policy not in custom:return original(values,eligible,baseline,read_fn,policy,seed,tolerance)
                    t=perf_counter();r=coverage_order(offer.inputs,eligible,values,tolerance=tolerance,policy=policy.removeprefix('goa_'));ms=(perf_counter()-t)*1000
                    meta.update(eligible=r.eligible,pool=r.pool,pair_distances=r.pair_distances,numeric_bytes=r.numeric_bytes,selection_ms=ms)
                    return r.indices,tuple(float(read_fn(i))for i in r.indices)
                try:
                    sampling.POLICIES=(*old_policies,*custom);sampling._questions=hook
                    t=perf_counter();d=sampling.screen(review,offer.inputs,offer.source,read,policy=policy,seed=seed+19,local=False);ms=(perf_counter()-t)*1000
                finally:sampling.POLICIES=old_policies;sampling._questions=original
                if len(seen)!=4 or tuple(seen)!=d.index:raise ValueError('unequal probe budget')
                arms[policy]=d;arms[policy+'_local']=d.restrict()
                cost.append(dict(seed=seed,kind=kind,policy=policy,screen_ms=ms,acquired=len(seen),**meta))
            if kind=='stable':stable={k:d.key for k,d in arms.items()}
            if kind=='after_probes'and stable!={k:d.key for k,d in arms.items()}:raise ValueError('late change known before hidden test')
            paired[kind].append(outcome(seed,arms,w.block(4)))
    result=aggregate(paired,'random')
    result.update(reference_commit=REFERENCE,reference_pins=PINS,cost=cost,caveat='Only new GOA probe order; original HKB-U14 checker via dedicated process hook, no code or branch mutation. Fresh paired synthetic seeds, exactly four observations per method, no hidden target read before all arms locked. Late regime change impossible before new measurement.')
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--reference',type=Path,required=True);a=p.parse_args();print(json.dumps(run(a.reference),indent=2,allow_nan=False))
