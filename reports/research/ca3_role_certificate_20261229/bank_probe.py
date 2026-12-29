"""Post-follow-up stress: many sequential writes into the same actual CA3 bank.
Not physical training; labels are controlled, never passed to admission.
"""
from pathlib import Path
import argparse,random,json,subprocess
import torch
from probe import PIN,ASSETS,digest,unit,thash,state,clock,encoded,token_content,native_read
from admission import decide
from certificate import fit_pair_maps,canonical_certificate,admit_retrieved
from ordered_followup import NEW,features,ordered_decision
from fixtures import FAMILIES,train_pairs,active,passive
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14
from ziwago.organism.trainer_handoff import runtime_source_sha256
from ziwago.cognition.language.parts.banks import ReadoutBanks
from ziwago.cognition.language.readout import DendriticPlateauMatrixReadout

def observations():
    base=[];later=[]
    for fi,(v,p,_) in enumerate(FAMILIES):
        for h,(a,b,c) in enumerate(NEW):
            n=(fi*len(NEW)+h)*4+1200
            base.extend([(active(a,v,b),n,'base'),(active(b,v,a),n+1,'reverse'),(passive(a,p,c),n+2,'replacement'),(f"The {b} is not {p} by the {a}.",n+3,'negation')])
            later.extend([(passive(a,p,b),n,'equivalent'),(f"It is the {b} that the {a} {v}.",n,'unseen_equivalent')])
    random.Random(20261229).shuffle(base);random.Random(20261230).shuffle(later)
    return base+later

@torch.no_grad()
def run_bank(core,maps,seed,arm):
    ro=DendriticPlateauMatrixReadout(d_vec=64,d_dend=8192,seed=seed+1405)
    keys=[];known=[];raw_rows=[];labels=[];rows=[];query=[]
    for text,label,kind in observations():
        ids=encoded(core,text);cert,key,raw,ordered=features(core,ids,maps)
        q=raw if arm=='certificate_guard' else ordered
        sims=(ro.w_ca3_attractors@q).tolist();raw_sims=[float(torch.dot(x,raw)) for x in raw_rows]
        d=decide(key,keys,sims) if arm=='certificate_guard' else ordered_decision(key,cert is not None,keys,known,sims,raw_sims)
        before=state(ro)
        if d.pole is None:
            idx=None;s=None;assert state(ro)==before
        else:
            idx=ReadoutBanks._imprint_ca3_pole(ro,q,token_content(core,key),[label],1.5)
            assert idx==d.pole
            s=ro.register_episode_trace(idx,[label,50256])
            if d.action=='allocate':
                keys.append(key);known.append(cert is not None);raw_rows.append(raw.clone());labels.append(label)
        rows.append(dict(text=text,label=label,kind=kind,key=key,cert=cert,action=d.action,written=idx,status=s,sha=thash(q),old_label=None if idx is None else labels[idx],before=before,after=state(ro)))
        query.append((q,key))
    for row,(q,key) in zip(rows,query):
        r=native_read(ro,q,key)
        row['retrieved']=r
        row['correct_trace']=(r>=0 and ro.episode_trace(r)==[row['label'],50256])
        row['own_pole_correct']=(row['written'] is not None and r==row['written'])
        gate=admit_retrieved(key,keys,r)
        row['read_admitted']=gate is not None
        row['admitted_correct']=None if gate is None else row['correct_trace']
    return dict(seed=seed,arm=arm,poles=len(ro.w_ca3_attractors),ambiguous=sum(ro.episode_trace_status(i)=='ambiguous' for i in range(len(ro.w_ca3_attractors))),rows=rows)
def run(a):
    assert subprocess.check_output(['git','-C',str(a.source),'rev-parse','HEAD'],text=True).strip()==PIN
    assert not subprocess.check_output(['git','-C',str(a.source),'status','--porcelain','--untracked-files=no'],text=True).strip()
    assert {n:digest((a.assets/'data/gpt2'/n).read_bytes()) for n in ASSETS}==ASSETS
    torch.set_num_threads(1);torch.set_num_interop_threads(1);out=[]
    for seed in (71,72):
        core=ZiwagoPureSynapticDialogueOrganismV14(root=a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
        core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False;core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
        maps=[fit_pair_maps([(encoded(core,x),encoded(core,y)) for x,y in train_pairs(v,p)]) for v,p,_ in FAMILIES]
        for arm in ('certificate_guard','ordered_guard'):
            result=run_bank(core,maps,seed,arm)
            out.append(result);print(seed,arm,result['poles'],result['ambiguous'],flush=True)
        assert clock(core)==[0,0,0]
    with a.out.open('x') as f:json.dump(dict(source=PIN,runtime_source_sha256=runtime_source_sha256(),physical_ticks=0,cases=out),f,indent=2,allow_nan=False);f.write('\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);run(p.parse_args())
