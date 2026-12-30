"""Follow-up: real query preparation ticks including motor, no teacher/physical learning.
The first experiment chose all 12 families before running. This corroboration
selects 4 contrast families and 2 paraphrase controls after the component run.
"""
import argparse,json,subprocess
from pathlib import Path
import torch
from probe import PIN,ASSETS,digest,cue,state,unit,thash,read_raw
from fixtures import FAMILIES
from admission import decide
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14
from ziwago.cognition.language.parts.banks import ReadoutBanks
from ziwago.organism.trainer_handoff import runtime_source_sha256

SELECT=(('negate','contrast'),('agency','contrast'),('ownership','contrast'),('comparison','contrast'),('agency','paraphrase'),('negate','paraphrase'))
def clocks(c):
    return [int(c.chemistry.tick),int(c.moe_cortex.global_clock_tick),int(c.moe_cortex.synaptic_mesh.total_steps)]
@torch.no_grad()
def case(a,seed,family,kind,arm):
    _,base,para,contrast=next(f for f in FAMILIES if f[0]==family)
    core=ZiwagoPureSynapticDialogueOrganismV14(root=a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
    core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False;core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
    assert not core.use_ngrams and getattr(core,'ca3_contrast_memory',None) is None
    ro=core.dendritic_plateau_readout
    assert len(ro.w_ca3_attractors)==0 and clocks(core)==[0,0,0]
    rows=[];owners=[]
    for text,label in ((base,4077),(contrast if kind=='contrast' else para,7872 if kind=='contrast' else 4077)):
        ids,content,raw,filtered=cue(core,text)
        before_tick=clocks(core);before=state(ro);updates=int(core.spiking_language_loop.total_updates)
        q,poles,first=core._prepare_language_query(text,raw.clone(),use_ngrams=False,fast=True,hippocampal_learning_override=False)
        q=unit(core._decoder_query(q,poles))
        after_tick=clocks(core)
        assert all(y-x==len(poles)+1 for x,y in zip(before_tick,after_tick)),(before_tick,after_tick,len(poles))
        assert before==state(ro)
        assert int(core.spiking_language_loop.total_updates)==updates
        raw_sims=(ro.w_ca3_attractors@raw).tolist()
        stock_sims=(ro.w_ca3_attractors@q).tolist()
        decision=decide(ids,owners,raw_sims) if arm=='guard' else None
        if decision and decision.pole is None:
            idx=None;s=None;assert state(ro)==before
        else:
            idx=ReadoutBanks._imprint_ca3_pole(ro,q if arm=='stock' else raw,list(content),[label],1.5)
            s=ro.register_episode_trace(idx,[label,50256])
            if decision:
                assert idx==decision.pole
                if decision.action=='allocate':owners.append(ids)
        rows.append(dict(text=text,ids=ids,raw_sims=raw_sims,stock_sims=stock_sims,raw_sha=thash(raw),prepared_sha=thash(q),selected=list(core.last_selected_ca3_pole_indices),ticks_before=before_tick,ticks_after=after_tick,poles=len(poles),action=decision.action if decision else 'native',written=idx,status=s,before=before,after=state(ro),sll_updates=updates))
    return dict(seed=seed,family=family,kind=kind,arm=arm,rows=rows,final=clocks(core),old_trace_intact=ro.episode_trace(rows[0]['written'])==[4077,50256],same_pole=rows[0]['written']==rows[1]['written'],deferred=rows[1]['written'] is None)
def run(a):
    assert subprocess.check_output(['git','-C',str(a.source),'rev-parse','HEAD'],text=True).strip()==PIN
    assert not subprocess.check_output(['git','-C',str(a.source),'status','--porcelain','--untracked-files=no'],text=True).strip()
    assert {n:digest((a.assets/'data/gpt2'/n).read_bytes()) for n in ASSETS}==ASSETS
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    results=[]
    for seed in (71,72):
        for family,kind in SELECT:
            for arm in ('stock','guard'):
                r=case(a,seed,family,kind,arm)
                results.append(r);print(seed,family,kind,arm,r['final'],r['old_trace_intact'],r['same_pole'],r['deferred'],flush=True)
    data={'source':PIN,'runtime_source_sha256':runtime_source_sha256(),'selection':'post-component corroboration, two seeds, base-first only','cases':results,'total_physical_ticks':sum(x['final'][0] for x in results),'teacher_updates':0}
    with a.out.open('x') as f:json.dump(data,f,indent=2,allow_nan=False);f.write('\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);run(p.parse_args())
