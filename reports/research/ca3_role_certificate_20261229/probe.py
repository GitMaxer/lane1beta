"""Detached controlled comparison using actual GPT2 BPE, VSA query, native CA3 writer."""
import argparse, hashlib,json,subprocess,time
from pathlib import Path
import torch
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14
from ziwago.organism.trainer_handoff import runtime_source_sha256
from ziwago.cognition.language.parts.banks import ReadoutBanks
from ziwago.cognition.language.parts.readout_math import ReadoutMath
from ziwago.cognition.language.readout import DendriticPlateauMatrixReadout
from ziwago.cognition.language.role_alignment import transport_event
from fixtures import FAMILIES,TRAIN,HELDOUT,active,passive,train_pairs,cases
from certificate import fit_pair_maps,canonical_certificate
from admission import decide

PIN='4aa429014f4a06ddc96b5140081389e98d477b6b'
ASSETS={'vocab.json':'196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783','merges.txt':'1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5'}
def digest(x):return hashlib.sha256(x).hexdigest()
def thash(x):return digest(x.detach().cpu().contiguous().numpy().tobytes())
def state(ro):
    return [thash(getattr(ro,k)) for k in ('w_ca3_attractors','w_ca3_sdr','w_ca3_salience','w_episode_trace','w_episode_trace_len','sdr_column_usage')]
def unit(x):return torch.nn.functional.normalize(x,p=2,dim=0)
def clock(c):return [int(c.chemistry.tick),int(c.moe_cortex.global_clock_tick),int(c.moe_cortex.synaptic_mesh.total_steps)]
def encoded(core,text):
    ids=tuple(core.encode_text(text))
    assert tuple(core.encode_text(core.decode_tokens(list(ids))))==ids
    return ids
def token_content(core,ids):return core.clause_content_ids(list(ids)) or list(ids)
def native_read(ro,q,ids):
    ReadoutMath.clean_up_stimulus_in_ca3_attractor(ro,q,q_sdr2048=ReadoutMath.compute_cortical_sdr2048(list(ids),normalize=False))
    return int(ro.last_top_pole_idx)
@torch.no_grad()
def case(core,maps,texts,labels,arm,seed):
    ro=DendriticPlateauMatrixReadout(d_vec=64,d_dend=8192,seed=seed+1405)
    keys=[]; rows=[]
    for text,label in zip(texts,labels):
        ids=encoded(core,text);cert=canonical_certificate(ids,maps)
        use=ids if arm=='raw_guard' or cert is None else cert[1]
        q=unit(core.compute_stimulus_vec64(list(use)))
        sims=(ro.w_ca3_attractors@q).tolist()
        before=state(ro);d=decide(use,keys,sims)
        if d.pole is None:
            idx=None;s=None;assert state(ro)==before
        else:
            idx=int(ReadoutBanks._imprint_ca3_pole(ro,q,token_content(core,use),[label],1.5))
            assert idx==d.pole
            s=ro.register_episode_trace(idx,[label,50256])
            if d.action=='allocate':keys.append(use)
        rows.append(dict(text=text,ids=ids,certificate=cert,used=use,q_sha=thash(q),similarities=sims,action=d.action,written=idx,status=s,before=before,after=state(ro)))
    read=[]
    for row in rows:
        a,b=row['ids'],row['used']
        read.append(dict(original=native_read(ro,unit(core.compute_stimulus_vec64(list(a))),a),transported=native_read(ro,unit(core.compute_stimulus_vec64(list(b))),b)))
    i,j=[x['written'] for x in rows]
    return dict(rows=rows,retrieval=read,shared=(i==j),distinct=j is not None and i!=j,deferred=j is None,old_intact=ro.episode_trace(i)==[labels[0],50256],both_original_routes=(j is not None and all(x['original']==p for x,p in zip(read,(i,j)))),both_transported_routes=(j is not None and all(x['transported']==p for x,p in zip(read,(i,j)))))
def run(a):
    assert subprocess.check_output(['git','-C',str(a.source),'rev-parse','HEAD'],text=True).strip()==PIN
    assert not subprocess.check_output(['git','-C',str(a.source),'status','--porcelain','--untracked-files=no'],text=True).strip()
    assets={n:digest((a.assets/'data/gpt2'/n).read_bytes()) for n in ASSETS};assert assets==ASSETS
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    results=[];calibration=[];bad=[];t=time.monotonic()
    for seed in (71,72):
        core=ZiwagoPureSynapticDialogueOrganismV14(root=a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
        core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False;core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
        assert clock(core)==[0,0,0]
        all_pairs=[[(encoded(core,x),encoded(core,y)) for x,y in train_pairs(v,p)] for v,p,_ in FAMILIES]
        maps=[fit_pair_maps(pairs) for pairs in all_pairs]
        calibration.append({'seed':seed,'pairs':all_pairs,'maps':maps})
        for fi,(v,p,other) in enumerate(FAMILIES):
            for h,(x,y,z) in enumerate(HELDOUT):
                for kind,left,right,equiv in cases(v,p,other,x,y,z):
                    for reverse in ((False,) if kind=='exact' else (False,True)):
                        texts=(right,left) if reverse else (left,right)
                        labels=(4077,4077) if equiv else ((7872,4077) if reverse else (4077,7872))
                        ids=[encoded(core,s) for s in texts];certs=[canonical_certificate(i,maps) for i in ids]
                        native=[transport_event(i,[m[0] for m in maps]) for i in ids]
                        r=dict(seed=seed,family=fi,heldout=h,kind=kind,equivalent=equiv,reverse=reverse,certificate_equal=(certs[0] is not None and certs[0]==certs[1]),native_transformed_equal=(native[0]==native[1]),raw_equal=ids[0]==ids[1],native_forward_changed=[tuple(n)!=i for n,i in zip(native,ids)])
                        for arm in ('raw_guard','certificate_guard'):r[arm]=case(core,maps,texts,labels,arm,seed)
                        results.append(r)
            # Negative identifiability control: consistent but semantically wrong paired evidence.
            wrong_pairs=[(encoded(core,active(x,v,y)),encoded(core,passive(y,p,x))) for x,y in TRAIN]
            wrong=fit_pair_maps(wrong_pairs)
            for x,y,z in HELDOUT:
                wrong_c=canonical_certificate(encoded(core,passive(y,p,x)),[wrong])
                correct_c=canonical_certificate(encoded(core,active(x,v,y)),[wrong])
                bad.append(dict(seed=seed,family=fi,active=active(x,v,y),swapped_passive=passive(y,p,x),wrong_maps=wrong,certifies_false_equivalence=wrong_c is not None and wrong_c==correct_c))
            print(seed,v,'done',round(time.monotonic()-t,2),flush=True)
        assert clock(core)==[0,0,0]
    with a.out.open('x') as f:json.dump(dict(source=PIN,runtime_source_sha256=runtime_source_sha256(),asset_sha256=assets,fixture_sha256=digest(Path(__file__).with_name('fixtures.py').read_bytes()),plan_sha256=digest(Path(__file__).with_name('PLAN.md').read_bytes()),torch_version=torch.__version__,physical_ticks=0,calibration=calibration,results=results,wrong_calibration=bad,elapsed=time.monotonic()-t),f,indent=2,allow_nan=False);f.write('\n')
    print('done',len(results),'negative',len(bad),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);run(p.parse_args())
