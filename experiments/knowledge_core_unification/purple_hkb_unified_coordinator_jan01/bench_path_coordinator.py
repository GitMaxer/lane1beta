"""Fresh actual one-authority law + factor + directed bridge + source read.
No native claim. Compare same authored source histories on strong flat and
compact carriers, actual mutation, exact source/current receiver.
"""
from pathlib import Path
import json,time
from experiments.knowledge_core_unification.hkb.contract import require
from experiments.knowledge_core_unification.hkb.superposition import _probe
from experiments.knowledge_core_unification.purple_hkb_deep_law_jan01.histories import request
from experiments.knowledge_core_unification.purple_hkb_one_body_query_jan01.fixture import prefix_ops
from experiments.knowledge_core_unification.purple_hkb_fast_tape_jan01.fixture import revision
from experiments.knowledge_core_unification.purple_hkb_packed_domains_jan01.domains import slot
from experiments.knowledge_core_unification.purple_hkb_compact_issuance_jan01.accounting import heap
from source31 import build,panel,writes,revoke,bridge_key,BRIDGE
from deep30strict import PathCue
from path31 import BridgePublic
from fixture import combined
from path_coordinator import PathCoordinator
from bench29 import reachable_numeric

def timed(fn):
    t=time.perf_counter();z=fn();return z,(time.perf_counter()-t)*1000

def run(seed,rep):
    (w,fw,core,l),boot=timed(lambda:combined(seed,rep=rep,factor_world=build(80303,'raw')))
    c=PathCoordinator(core);act=core.domains.active();samples=[next(s for s in w.held if slot(s.cell)==i)for i in act]
    qs=tuple((request(s),8)for s in samples);cues={k:PathCue(v)for k,v in panel(fw).items()}
    path=(cues['switch01'],cues['alias_wrong_object'],cues['switch12']);factor=(path[0].cues[0],)
    read=(_probe(bridge_key(fw['tag'],fw['xs'][fw['s1']],BRIDGE[0],fw['axes'][0][0])).wire(),)
    c0,c1,_=fw['axes'][0];rows=[];prior=None
    def step(name,exp,nlaw,change=None,paths=path):
        nonlocal prior
        raw,t=timed(lambda:c.exchange(read,factor,qs,paths));x=json.loads(raw);ok,verify=timed(lambda:c.verify(raw,read,factor,qs,paths));require(ok,'same-source current typed receiver')
        if prior is not None:require(prior!=raw,'source/proof mutation did not change frame')
        prior=raw
        statuses=[p.get('result',p)['status']for p in x['path_resonances']];require(statuses==exp,'unexpected bridge path result')
        law=x['domain_hypotheses']['results'];require(sum(z['status']=='hypothesis'for z in law)==nlaw,'unexpected law result')
        if c.current_source()[1]is not None:
            receiver,ms=timed(lambda:BridgePublic(core.factor))
            require(all(json.loads(receiver.solve(q))==r for q,r in zip(paths,x['path_resonances'],strict=True)),'independent current bridge roster parity')
            require(reachable_numeric(c)==dict(raw=0,compact=1),'duplicate raw M')
        else:ms=None
        rows.append(dict(phase=name,state=c.current_source(),path_status=statuses,law_status=[z['status']for z in law],source_status=x['source_reads'][0]['body']['factual']['status'],geometry_status=x['source_reads'][0]['body']['geometry']['status'],issue_ms=t,verify_ms=verify,receiver_bridge_boot_ms=ms,heap=heap(c),model_heap=core.domains.size(),mutation=change))
        return x
    # Positive x bridge, aliased y still forbidden (actual source absent).
    old=step('initial',['candidate_only','unresolved_refusal','candidate_only'],0)
    h=core.domains.state.handles;z=c.write(prefix_ops(samples,'held-prefix')+writes(fw,'new-alias-bridge',c0,BRIDGE[1],c1,fw['ys'][fw['s1']],fw['bf']['alias']))
    require(z['domain']['invalidated_domains']==() and all(a is b for a,b in zip(h,core.domains.state.handles)),'independent domains changed on prefix/bridge acquire')
    step('shared_acquire',['candidate_only']*3,len(samples),z)
    z=c.write(revoke(fw,'new-alias-bridge'));step('bridge_revoke',['candidate_only','unresolved_refusal','candidate_only'],len(samples),z)
    i=act[0];s=next(s for s in w.fit if slot(s.cell)==i);z=c.write(tuple(revision(s,1,0,.2,restore=True)))
    require(z['domain']['invalidated_domains']==(i,),'targeted actual law invalidation')
    step('law_stale',['candidate_only','unresolved_refusal','candidate_only'],len(samples)-1,z)
    q=core.domains.confirm();require(q['admitted']==(i,),'independent explicit local law confirm')
    step('law_confirm',['candidate_only','unresolved_refusal','candidate_only'],len(samples),q)
    ops=writes(fw,'alias-reacquired',c0,BRIDGE[1],c1,fw['ys'][fw['s1']],fw['bf']['alias']);core.body.combined_budget=core.body.allocation()['combined']
    z=c.write(ops);require(z['source_change']=='source_committed_memory_pending','actual source pending')
    step('pending',['pending_memory']*3,0,z)
    z=c.resume(budget=100000000);step('resume',['candidate_only']*3,len(samples),z)
    return dict(seed=seed,rep=rep,fit=l.fit_count,cal=l.cal_count,held=len(samples),depth=fw['depth'],boot_ms=boot,rows=rows)
if __name__=='__main__':
    out=[]
    for seed,rep in ((286301,'flat'),(286301,'compact')):
        r=run(seed,rep);out.append(r);Path('path_results.json').write_text(json.dumps(out,indent=2)+'\n');print(seed,rep,[(x['phase'],x['path_status'],x['law_status'])for x in r['rows']],flush=True)
