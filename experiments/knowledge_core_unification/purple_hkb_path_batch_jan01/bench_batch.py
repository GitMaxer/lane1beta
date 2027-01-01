"""Exact current proof reuse, matched sequential source receiver.
Two actual source sizes, separate strong baseline unchanged.
"""
from pathlib import Path
import json,time,random,statistics
from experiments.knowledge_core_unification.hkb.contract import require
from source31 import build,panel,writes,revoke,BRIDGE
from deep30strict import PathCue
from carrier29 import CarrierAdapter
from public29 import FactorPublic
from path31 import BridgePublic
from bench29 import theta
from fixture import combined
from path_coordinator import PathCoordinator
from batch import issue,verify

def timed(fn):
    t=time.perf_counter();z=fn();return z,(time.perf_counter()-t)*1000

def run(kind):
    if kind=='small':
        w=build(80301,'persistent');a=CarrierAdapter(w,theta());p=BridgePublic(FactorPublic(a))
        def write(ops):w['body'].write(ops);p.sync_after_external()
    else:
        lw,w,core,l=combined(286801,rep='flat',factor_world=build(80303,'raw'));root=PathCoordinator(core);p=root.path
        def write(ops):root.write(ops)
    q={k:PathCue(v)for k,v in panel(w).items()};panels={
      'single':(q['switch01'],),
      'same4':(q['switch01'],)*4,
      'shared4':tuple(q[k]for k in ('switch01','two_switches012','switch12','role_mix')),
      'mixed8':tuple(q[k]for k in ('clean','switch01','switch12','two_switches012','alias_wrong_object','reverse10','role_mix','unknown'))}
    rr=random.Random(286801 if kind=='large'else 80301);rows=[]
    def pair(name,qs,budget=1<<20):
        order=rr.sample(('plain','batch'),2);vals={};times={}
        for arm in order:
            fn=(lambda:tuple(p.solve(x)for x in qs)) if arm=='plain'else(lambda:issue(p,qs,budget=budget))
            vals[arm],times[arm]=timed(fn)
        raw,stats=vals['batch'];require(raw==vals['plain'],'exact full separate path frame parity')
        # Independent current exact receiver as separate charged verification.
        ok,vms=timed(lambda:verify(raw,p,qs,budget=budget));require(ok,'byte exact batch receiver')
        rows.append(dict(panel=name,queries=len(qs),budget=budget,source_epoch=p.current_surface()[0],plain_ms=times['plain'],batch_ms=times['batch'],verify_ms=vms,stats=stats,bytes=sum(map(len,raw))))
        Path('partial_'+kind+'.json').write_text(json.dumps(rows,indent=2)+'\n')
        return raw
    for name,qs in panels.items():pair(name,qs)
    # Zero-budget exact fallback demonstrates no hidden unlimited proof cache.
    pair('zero_cache',panels['shared4'],0)
    old=pair('before_mutation',panels['shared4'])
    c0,c1,_=w['axes'][0];ops=writes(w,'alias-batch-test',c0,BRIDGE[1],c1,w['ys'][w['s1']],w['bf']['alias'])
    write(ops);require(not verify(old,p,panels['shared4']),'prior proof accepted at another source epoch')
    pair('actual_alias_acquire',panels['mixed8']);write(revoke(w,'alias-batch-test'));pair('actual_alias_revoke',panels['mixed8'])
    return dict(kind=kind,actual_source_rows=len(p.body.owner._active),rows=rows)
if __name__=='__main__':
    out=[]
    for kind in ('small','large'):
        r=run(kind);out.append(r);Path('batch_results.json').write_text(json.dumps(out,indent=2)+'\n');print(kind,[(x['panel'],x['plain_ms'],x['batch_ms'],x['stats']['hits'])for x in r['rows']],flush=True)
