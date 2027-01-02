"""Detached actual HKB epoch-revision adversarial recursive cold controls.

No production revision, no retained warm recursive state. A deliberately
rehashed/re-pinned old proof is tested against current full closure to expose
why unchanged positive witness rows cannot establish current completeness.
"""
import argparse,json
from dataclasses import fields,is_dataclass,replace
from pathlib import Path
from .benchmark_proofs_hkb import load_core,OWNER
from .benchmark_recursive_reasoning import fixture,oracle,actual,FULL,S
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin
from .proofs import Receipt
from .recursive_reasoning import certified_recursive_read,verify_recursive
from .regular_recursive import certified_regular_read,verify_regular
from .left_regular import certified_left_regular_read,verify_left_regular
from functools import partial

def forged_repin(r,pin):
    """Adversarial: only change scope/generation receipts, no new evidence."""
    def walk(x):
        if type(x) is Receipt:return replace(x,version=pin.generation,scope_version=pin.scope_version)
        if type(x) is tuple:return tuple(walk(y) for y in x)
        if is_dataclass(x):return replace(x,**{f.name:walk(getattr(x,f.name)) for f in fields(x)})
        return x
    return replace(walk(r),pin=pin)

def cases(core,ori):
    es=[(0,1),(1,2),(2,0)];a='x0' if ori=='left' else 'x2'
    w,q,laws=fixture(core,4,es,direction=ori,seed=False,extra=[(a,'reach','x1','baseA')]);base=w.lookup(S,a,'reach')[0]
    yield 'delete_last_grounding',w,w.revise(retract=(base.key,)),q,laws
    w,q,laws=fixture(core,4,es,direction=ori,seed=False,extra=[(a,'reach','x1','baseA'),(a,'reach','x1','baseB')]);base=w.lookup(S,a,'reach')[0]
    yield 'delete_one_independent_grounding',w,w.revise(retract=(base.key,)),q,laws
    w,q,laws=fixture(core,4,es,direction=ori,seed=False,extra=[(a,'reach','x1','baseA')]);new=core.Fact('new_head',S,'x0','reach','x3','new_external')
    yield 'add_competing_head',w,w.revise(add=(new,)),q,laws
    w,q,laws=fixture(core,4,[(0,1),(1,2)],direction=ori,guarded=True,guards=[(0,'yes'),(1,'yes')]);new=core.Fact('new_conflict',S,'x0','g','no','independent_guard')
    yield 'add_conflicting_guard',w,w.revise(add=(new,)),q,laws
    w,q,laws=fixture(core,4,[(0,1),(1,2)],direction=ori);new=core.Fact('new_edge',S,'x2','edge','x3','external_edge')
    yield 'add_new_edge',w,w.revise(add=(new,)),q,laws
    w,q,laws=fixture(core,4,[(0,1),(1,2)],direction=ori,extra=[('x0','edge','x1','corroborating_edge')]);old=w.lookup(S,'x0','edge')[0]
    yield 'delete_one_edge_source',w,w.revise(retract=(old.key,)),q,laws

def sem(r,method):
    return actual(r) if method=='generic' else (r.status,{v.object:v.status for v in r.values})

def run(core):
    b=bind_hkb_read(core.read);rows=[];errors=[]
    for ori in ('left','right'):
        spec=(partial(certified_left_regular_read,global_suffix=True),verify_left_regular) if ori=='left' else (certified_regular_read,verify_regular)
        for name,w,w2,q,laws in cases(core,ori):
            p0,p0cost=caller_catalog_pin(b,w,laws,owner=OWNER,context=S);p1,p1cost=caller_catalog_pin(b,w2,laws,owner=OWNER,context=S);expected0=oracle(w,q,laws);expected1=oracle(w2,q,laws)
            row={'orientation':ori,'case':name,'expected_before':expected0,'expected_after':expected1,'pin_work_before':p0cost,'pin_work_after':p1cost}
            for method,(fn,vf) in [('generic',(certified_recursive_read,partial(verify_recursive,completeness_mode='closure'))),('specialized',spec)]:
                old=fn(b,w,p0,q,laws,total_work_units=FULL.max_work_units,budget=FULL);new=fn(b,w2,p1,q,laws,total_work_units=FULL.max_work_units,budget=FULL)
                if not old.complete or sem(old.result,method)!=expected0:errors.append((ori,name,method,'old_mismatch'));continue
                if expected1[0]=='refused':
                    if new.complete or new.status!='refused':errors.append((ori,name,method,'new_conflict_not_refused',new.reason))
                elif not new.complete or sem(new.result,method)!=expected1:errors.append((ori,name,method,'cold_revision_mismatch',new.reason))
                stale=vf(b,w2,laws,old.result,pin=p1,query=q,budget=FULL);forged=vf(b,w2,laws,forged_repin(old.result,p1),pin=p1,query=q,budget=FULL)
                if stale.ok or forged.ok:errors.append((ori,name,method,'stale_or_repin_accepted',stale.reason,forged.reason))
                row[method]={'before_cold_work':old.work,'after_cold_work':new.work,'after_full_cold_plus_pin_work':new.work+p1cost,'after_complete':new.complete,'after_status':new.status,'stale_rejected':not stale.ok,'stale_work':stale.work,'repin_rejected':not forged.ok,'repin_work':forged.work,'repin_reason':forged.reason}
            rows.append(row)
    return {'detached_actual_HKB_revisions':len(rows),'cold_and_adversarial_pairs':2*len(rows),'rows':rows,'errors':errors,'warning':'No warm recursive fact reuse, no production HKB revision. Rehashed old witness deliberately forged only for current independent verifier challenge.'}

def main():
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--out',required=True);a=p.parse_args();r=run(load_core(a.hkb_core));Path(a.out).write_text(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r.items() if k!='rows'},indent=2));assert not r['errors']
if __name__=='__main__':main()
