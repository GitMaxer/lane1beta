"""Detached follow-up: expand dependencies then corroborate native prep path."""
import argparse,subprocess,json
from pathlib import Path
from dataclasses import replace
import torch
from probe import PIN,ASSETS,digest,unit,encoded,clock,map_for,event,restore_event,fixture,compare_cleanup
from revision import UnsafeRevision,TENSORS,sha,state,equal,replay,seal,stage_revision,clone
from fixtures import FAMILIES,HOLDOUT,active,passive
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14
from ziwago.organism.trainer_handoff import runtime_source_sha256

def core(a,seed):
    c=ZiwagoPureSynapticDialogueOrganismV14(root=a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
    c.learning_enabled=False;c.life.learning_enabled=False;c.spiking_language_loop.learning_enabled=False;c.online_learning_enabled=False;c.dialogue_writes_enabled=False;c.external_online_learning_allowed=False
    return c
@torch.no_grad()
def adaptive_case(c,seed,fault,contradiction):
    v,p=FAMILIES[fault];good=map_for(c,v,p);bad=map_for(c,v,p,True)
    x,y=HOLDOUT[0];other=(fault+1)%3;v2,p2=FAMILIES[other];m2=map_for(c,v2,p2)
    stable=event(c,'retained-colliding',-1,active(x,v,y),1200,1.5,good)
    mutable=event(c,'changed',fault,passive(x,p,y),1201 if contradiction else 1200,1.5,bad)
    # Both original rows already have multiple event observations.
    repeat=replace(stable,eid='retained-repeat',gain=1.75)
    wrong_repeat=replace(mutable,eid='changed-repeat',gain=1.25)
    control=[]
    for i,(x2,y2) in enumerate(HOLDOUT[1:]):
        control.append(event(c,f'unrelated-{i}',other,active(x2,v2,y2),1400+i,1.5,m2))
    old_events=[stable,control[0],mutable,control[1],repeat,wrong_repeat,control[2]]
    new_events=[restore_event(c,e,good) if e.family==fault else e for e in old_events]
    links=[('unrelated-0','changed'),('changed','unrelated-1'),('retained-repeat','unrelated-2'),('unrelated-2','changed-repeat')]
    old,assign=replay(old_events,links,seed);before=state(old);proof=seal(old_events,assign,links,old)
    assert assign['retained-colliding']!=assign['changed']
    def refuse(expand,max_affected=None):
        try:stage_revision(old,old_events,assign,links,proof,new_events,seed,expand=expand,max_affected=max_affected)
        except UnsafeRevision as exc:return str(exc)
        return 'unexpected_acceptance'
    initial=refuse(False);budget=refuse(True,2)
    revised,own,meta=stage_revision(old,old_events,assign,links,proof,new_events,seed,expand=True,max_affected=4)
    oracle,expected=replay(new_events,links,seed)
    assert state(old)==before
    return dict(seed=seed,fault=fault,contradiction=contradiction,first_refusal=initial,budget_refusal=budget,meta=meta,byte_exact=equal(revised,oracle),ownership_exact=own==expected,links_exact=revised.w_ca3_episode_links==oracle.w_ca3_episode_links,old_unchanged=state(old)==before,shared_corrected=own['retained-colliding']==own['changed'],corrected_trace_status=revised.episode_trace_status(own['changed']),state=state(revised),oracle=state(oracle),assign=own,original_assign=assign)
@torch.no_grad()
def physical_arm(a,seed,bank,events,assignment):
    c=core(a,seed)
    c.dendritic_plateau_readout=clone(bank,seed)
    result=[]
    for e in events:
        prompt=c.decode_tokens(list(e.original))
        raw=c.compute_stimulus_vec64(list(e.original))
        before=clock(c);old=state(c.dendritic_plateau_readout)
        q,poles,first=c._prepare_language_query(prompt,raw,fast=True,hippocampal_learning_override=False)
        q=c._decoder_query(q,poles)
        after=clock(c);delta=[b-a for a,b in zip(before,after)]
        assert delta==[len(poles)+1]*3 and old==state(c.dendritic_plateau_readout)
        assert int(c.spiking_language_loop.total_updates)==0
        selected=list(c.last_selected_ca3_pole_indices)
        actual=selected[0] if len(selected)==1 else None
        trace=c.dendritic_plateau_readout.episode_trace(actual) if actual is not None else []
        result.append(dict(eid=e.eid,ticks_before=before,ticks_after=after,query_sha=sha(q),selected=selected,expected=assignment[e.eid],trace=trace,expected_response=e.response,correct=trace==list(e.response),row_correct=actual==assignment[e.eid],active_zones=list(map(str,first.active_expert_names))))
    return dict(rows=result,ticks=clock(c)[0])
def run(a):
    assert subprocess.check_output(['git','-C',str(a.source),'rev-parse','HEAD'],text=True).strip()==PIN
    assert not subprocess.check_output(['git','-C',str(a.source),'status','--porcelain','--untracked-files=no'],text=True).strip()
    assets={n:digest((a.assets/'data/gpt2'/n).read_bytes()) for n in ASSETS};assert assets==ASSETS
    torch.set_num_threads(1);torch.set_num_interop_threads(1);rows=[];phys=[]
    for seed in (71,72):
        c=core(a,seed)
        for f in range(3):
            for bad in (False,True):
                r=adaptive_case(c,seed,f,bad);rows.append(r);print(seed,f,bad,r['byte_exact'],r['meta']['rounds'],flush=True)
        old_events,revised,links,_,_=fixture(c,0,20261229);old,assign=replay(old_events,links,seed);proof=seal(old_events,assign,links,old)
        staged,own,_=stage_revision(old,old_events,assign,links,proof,revised,seed,expand=True)
        oracle,expected=replay(revised,links,seed)
        # Fixed 8 prompts from the corrected family: both directions and both
        # realizations for the first two held-out entity pairs.
        chosen=sorted([e for e in revised if e.family==0 and e.eid.startswith(('0:0:','0:1:'))],key=lambda e:e.eid)
        assert len(chosen)==8
        arms={'old':physical_arm(a,seed,old,chosen,assign),'staged':physical_arm(a,seed,staged,chosen,own),'oracle':physical_arm(a,seed,oracle,chosen,expected)}
        phys.append(dict(seed=seed,arms=arms,route_exact=arms['staged']==arms['oracle']))
        print(seed,'physical',[(k,v['ticks'],sum(x['correct'] for x in v['rows'])) for k,v in arms.items()],flush=True)
    total=sum(v['ticks'] for x in phys for v in x['arms'].values())
    with a.out.open('x') as f:json.dump(dict(source=PIN,runtime_source_sha256=runtime_source_sha256(),asset_sha256=assets,physical_ticks=total,sll_updates=0,plan_sha256=digest(Path(__file__).with_name('adaptive_plan.md').read_bytes()),results=rows,physical=phys),f,indent=2,allow_nan=False);f.write('\n')
    print('done',len(rows),total,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);run(p.parse_args())
