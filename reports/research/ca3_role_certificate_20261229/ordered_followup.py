"""Detached follow-up: native ordered sensory input on certified frames.
No retrieved pole or target IDs in cue construction/admission.
"""
import argparse,json,subprocess,time
from pathlib import Path
import torch
from probe import PIN,ASSETS,digest,unit,thash,state,clock,encoded,token_content,native_read,case
from admission import decide,Decision
from certificate import fit_pair_maps,canonical_certificate
from fixtures import FAMILIES,train_pairs,active,cases
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14
from ziwago.organism.trainer_handoff import runtime_source_sha256
from ziwago.cognition.language.parts.banks import ReadoutBanks
from ziwago.cognition.language.readout import DendriticPlateauMatrixReadout
from ziwago.cognition.language.query_preparation import build_ordered_residual

NEW=(
    ("sculptor","electrician","plumber"),
    ("night shift nurse","train conductor","librarian"),
    ("software developer","museum curator","accountant"),
    ("botanist","geologist","historian"),
)
def ordered_decision(key,known,keys,known_rows,sims,raw_sims):
    base=decide(key,keys,sims)
    # Exact same source/certificate still obeys native winning-row safety.
    if key in keys:return base
    if len(known_rows)!=len(keys) or len(raw_sims)!=len(keys):raise ValueError("unaligned evidence")
    if any((not known or not old_known) and score>=.985 for old_known,score in zip(known_rows,raw_sims)):
        return Decision('defer_uncertified_overlap',None)
    return base

@torch.no_grad()
def features(core,ids,maps):
    cert=canonical_certificate(ids,maps)
    use=ids if cert is None else cert[1]
    raw=unit(core.compute_stimulus_vec64(list(use)))
    if cert is None:return cert,use,raw,raw
    ordered,_=build_ordered_residual(core,core.decode_tokens(list(use)),raw,token_ids=list(use))
    return cert,use,raw,unit(ordered)
@torch.no_grad()
def ordered_case(core,maps,texts,labels,seed):
    ro=DendriticPlateauMatrixReadout(d_vec=64,d_dend=8192,seed=seed+1405)
    keys=[];known=[];raw_rows=[];rows=[];queries=[]
    for text,label in zip(texts,labels):
        ids=encoded(core,text);cert,key,raw,q=features(core,ids,maps)
        sims=(ro.w_ca3_attractors@q).tolist()
        raw_sims=[float(torch.dot(x,raw)) for x in raw_rows]
        d=ordered_decision(key,cert is not None,keys,known,sims,raw_sims)
        before=state(ro)
        if d.pole is None:
            idx=None;s=None;assert state(ro)==before
        else:
            idx=ReadoutBanks._imprint_ca3_pole(ro,q,token_content(core,key),[label],1.5)
            assert idx==d.pole
            s=ro.register_episode_trace(idx,[label,50256])
            if d.action=='allocate':
                keys.append(key);known.append(cert is not None);raw_rows.append(raw.clone())
        rows.append(dict(text=text,ids=ids,certificate=cert,used=key,raw_sha=thash(raw),q_sha=thash(q),raw_sim=raw_sims,similarities=sims,action=d.action,written=idx,status=s,before=before,after=state(ro)))
        queries.append((q,key))
    i,j=[x['written'] for x in rows]
    retrieved=[native_read(ro,q,k) for q,k in queries]
    return dict(rows=rows,shared=i==j,distinct=j is not None and i!=j,deferred=j is None,old_intact=ro.episode_trace(i)==[labels[0],50256],both_chosen_routes=(j is not None and retrieved==[i,j]),retrieved=retrieved)
def run(a):
    assert subprocess.check_output(['git','-C',str(a.source),'rev-parse','HEAD'],text=True).strip()==PIN
    assert not subprocess.check_output(['git','-C',str(a.source),'status','--porcelain','--untracked-files=no'],text=True).strip()
    assert {n:digest((a.assets/'data/gpt2'/n).read_bytes()) for n in ASSETS}==ASSETS
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    results=[];t=time.monotonic()
    for seed in (71,72):
        core=ZiwagoPureSynapticDialogueOrganismV14(root=a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
        core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False;core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
        assert clock(core)==[0,0,0]
        maps=[fit_pair_maps([(encoded(core,x),encoded(core,y)) for x,y in train_pairs(v,p)]) for v,p,_ in FAMILIES]
        for fi,(v,p,other) in enumerate(FAMILIES):
            for h,(x,y,z) in enumerate(NEW):
                data=list(cases(v,p,other,x,y,z))
                data.append(('cross_family',active(x,v,y),active(x,FAMILIES[(fi+1)%len(FAMILIES)][0],y),False))
                for kind,left,right,equiv in data:
                    for reverse in ((False,) if kind=='exact' else (False,True)):
                        texts=(right,left) if reverse else (left,right)
                        labels=(4077,4077) if equiv else ((7872,4077) if reverse else (4077,7872))
                        r=dict(seed=seed,family=fi,heldout=h,kind=kind,equivalent=equiv,reverse=reverse)
                        for arm in ('raw_guard','certificate_guard'):r[arm]=case(core,maps,texts,labels,arm,seed)
                        r['ordered_guard']=ordered_case(core,maps,texts,labels,seed)
                        results.append(r)
            print(seed,v,'done',round(time.monotonic()-t,2),flush=True)
        assert clock(core)==[0,0,0]
    with a.out.open('x') as f:json.dump(dict(source=PIN,runtime_source_sha256=runtime_source_sha256(),physical_ticks=0,plan_sha256=digest(Path(__file__).with_name('followup_plan.md').read_bytes()),results=results,elapsed=time.monotonic()-t),f,indent=2,allow_nan=False);f.write('\n')
    print('done',len(results))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);run(p.parse_args())
