"""Detached native component experiment: exact caller clause/aggregation + real writer.
No prep ticks, no whole owner updates, no GPU/training claims.
"""
from pathlib import Path
import argparse, hashlib, subprocess, json, time
from collections import Counter
import torch
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14
from ziwago.organism.trainer_handoff import runtime_source_sha256
from ziwago.cognition.language.parts.readout_math import ReadoutMath
from ziwago.cognition.language.parts.banks import ReadoutBanks
from ziwago.cognition.language.readout import DendriticPlateauMatrixReadout
from fixtures import FAMILIES
from admission import decide

PIN='4aa429014f4a06ddc96b5140081389e98d477b6b'
ASSETS={'vocab.json':'196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783','merges.txt':'1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5'}
ARMS=('stock','raw','guard')
def digest(x): return hashlib.sha256(x).hexdigest()
def thash(x): return digest(x.detach().cpu().contiguous().numpy().tobytes())
def unit(x): return torch.nn.functional.normalize(x,p=2,dim=0)
def state(ro):
    return {k:thash(getattr(ro,k)) for k in ('w_ca3_attractors','w_ca3_sdr','w_ca3_salience','w_episode_trace','w_episode_trace_len','sdr_column_usage')}
def cue(core,text):
    ids=core.encode_text(text)
    content=core.clause_content_ids(ids) or ids
    return tuple(ids),tuple(content),unit(core.compute_stimulus_vec64(ids)),unit(core.compute_stimulus_vec64(content))
def native_clause(core,text,raw):
    poles=core.compute_clause_attractor_poles(text)
    selected=list(core.last_selected_ca3_pole_indices)
    return unit(core._decoder_query(poles[0],poles)),selected,len(poles)
def read_raw(ro, ids, raw):
    ReadoutMath.clean_up_stimulus_in_ca3_attractor(ro,raw,q_sdr2048=ReadoutMath.compute_cortical_sdr2048(ids,normalize=False))
    return int(ro.last_top_pole_idx)
@torch.no_grad()
def case(core,a,b,labels,arm,seed):
    ro=DendriticPlateauMatrixReadout(d_vec=64,d_dend=8192,seed=seed+1405)
    core.dendritic_plateau_readout=ro
    owners=[]; records=[]
    for text,label in zip((a,b),labels):
        ids,content,raw,filtered=cue(core,text)
        q_stock,selected,poles=native_clause(core,text,raw)
        raw_sims=(ro.w_ca3_attractors@raw).tolist()
        q=q_stock if arm=='stock' else raw
        sims=(ro.w_ca3_attractors@q).tolist()
        before=state(ro)
        if arm=='guard':
            decision=decide(ids,owners,raw_sims)
            action=decision.action
        else:
            decision=None;action='native'
        if decision is not None and decision.pole is None:
            idx=None;trace=None
            assert state(ro)==before
        else:
            idx=int(ReadoutBanks._imprint_ca3_pole(ro,q,list(content),[label],1.5))
            trace=ro.register_episode_trace(idx,[label,50256])
            if decision:
                assert idx==decision.pole
                if action=='allocate': owners.append(ids)
        records.append(dict(text=text,ids=ids,content=content,raw_sha=thash(raw),filtered_sha=thash(filtered),stock_sha=thash(q_stock),write_sha=thash(q),stock_selected=selected,stock_poles=poles,raw_sims=raw_sims,write_sims=sims,action=action,written=idx,status=trace,before=before,after=state(ro)))
    retrieval=[]
    for text in (a,b):
        ids,_,raw,_=cue(core,text)
        _,selected,n=native_clause(core,text,raw)
        native=selected[0] if len(selected)==1 else None
        raw_id=read_raw(ro,ids,raw)
        retrieval.append(dict(native=native,native_poles=n,raw=raw_id))
    final=[ro.episode_trace_status(i) for i in range(len(ro.w_ca3_attractors))]
    i,j=[r['written'] for r in records]
    return dict(records=records,retrieval=retrieval,final=final,old_trace_intact=ro.episode_trace(i)==[labels[0],50256],same_pole=i==j,distinct_poles=j is not None and i!=j,second_deferred=j is None,
                native_routes_correct=[r['native']==p if p is not None else None for r,p in zip(retrieval,(i,j))],raw_routes_correct=[r['raw']==p if p is not None else None for r,p in zip(retrieval,(i,j))])
def run(a):
    assert subprocess.check_output(['git','-C',str(a.source),'rev-parse','HEAD'],text=True).strip()==PIN
    assert not subprocess.check_output(['git','-C',str(a.source),'status','--porcelain','--untracked-files=no'],text=True).strip()
    assets={n:digest((a.assets/'data/gpt2'/n).read_bytes()) for n in ASSETS};assert assets==ASSETS
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    start=time.monotonic(); rows=[]
    for seed in (71,72):
        core=ZiwagoPureSynapticDialogueOrganismV14(root=a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
        core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False;core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
        for fam,base,para,contrast in FAMILIES:
            for kind,other,labels in [('repeat',base,(4077,4077)),('paraphrase',para,(4077,4077)),('contrast',contrast,(4077,7872))]:
                # Record both arrival orders except exact repeat, which is its own reversal.
                for rev in ((False,) if kind=='repeat' else (False,True)):
                    texts=(other,base) if rev else (base,other)
                    ys=labels[::-1] if rev else labels
                    ai,ac,aq,af=cue(core,texts[0]);bi,bc,bq,bf=cue(core,texts[1])
                    rr={'seed':seed,'family':fam,'kind':kind,'reverse':rev,'raw_ids_equal':ai==bi,'filtered_ids_equal':ac==bc,'raw_cos':float(torch.dot(aq,bq)),'filtered_cos':float(torch.dot(af,bf)),'filtered_cue_equal':thash(af)==thash(bf),'labels':ys}
                    for arm in ARMS:
                        rr[arm]=case(core,*texts,ys,arm,seed)
                    rows.append(rr)
            print(seed,fam,'completed',round(time.monotonic()-start,2),flush=True)
        assert int(core.chemistry.tick)==0 and int(core.moe_cortex.global_clock_tick)==0 and int(core.moe_cortex.synaptic_mesh.total_steps)==0
    out=dict(source=PIN,runtime_source_sha256=runtime_source_sha256(),assets=assets,torch_version=torch.__version__,fixture_sha256=digest(Path(__file__).with_name('fixtures.py').read_bytes()),plan_sha256=digest(Path(__file__).with_name('PLAN.md').read_bytes()),physical_ticks=0,rows=rows,elapsed=time.monotonic()-start)
    with a.out.open('x') as f:json.dump(out,f,indent=2,allow_nan=False);f.write('\n')
    print('done',len(rows),out['elapsed'])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);run(p.parse_args())
