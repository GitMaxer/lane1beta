"""Follow-up: exact source-byte identity guard, physical sensory control."""
import argparse,hashlib,json,subprocess
from pathlib import Path
import torch
from probe import PIN,ASSETS,digest,thash,native
from fixtures import PAIRS,PREFIXES
from span import recover,byte_ids,span_view
from admission import decide
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14
from ziwago.organism.trainer_handoff import runtime_source_sha256
from ziwago.cognition.language.parts.banks import ReadoutBanks
from ziwago.cognition.language.readout import DendriticPlateauMatrixReadout
def clock(c):return [int(c.chemistry.tick),int(c.moe_cortex.global_clock_tick),int(c.moe_cortex.synaptic_mesh.total_steps)]
def core(a,seed):
    c=ZiwagoPureSynapticDialogueOrganismV14(root=a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
    c.learning_enabled=False;c.life.learning_enabled=False;c.spiking_language_loop.learning_enabled=False;c.online_learning_enabled=False;c.dialogue_writes_enabled=False;c.external_online_learning_allowed=False
    return c
def state(ro):
    return [thash(getattr(ro,k)) for k in ('w_ca3_attractors','w_ca3_sdr','w_ca3_salience','w_episode_trace','w_episode_trace_len','sdr_column_usage')]
@torch.no_grad()
def guarded(c,seed,inputs,labels):
    ro=DendriticPlateauMatrixReadout(d_vec=64,d_dend=8192,seed=seed+1405)
    keys=[];rows=[]
    for ids,y in zip(inputs,labels):
        b,_=recover(c._id_to_token_raw,ids)
        key=tuple(b);q,report=span_view(c,ids)
        sims=(ro.w_ca3_attractors@q).tolist();d=decide(key,keys,sims)
        before=state(ro)
        if d.pole is None:
            idx=None;s=None;assert before==state(ro)
        else:
            # Write canonical byte-reconstructed BPE ids, not fragmentary observed
            # IDs. Decoder's own vocabulary/output tokens are untouched.
            idx=ReadoutBanks._imprint_ca3_pole(ro,q,list(report['exact_ids']),[y],1.5)
            assert idx==d.pole
            s=ro.register_episode_trace(idx,[y,50256])
            if d.action=='allocate':keys.append(key)
        rows.append(dict(action=d.action,index=idx,status=s,sha=thash(q),before=before,after=state(ro)))
    i,j=[x['index'] for x in rows]
    return dict(rows=rows,shared=i==j,deferred=j is None,distinct=j is not None and i!=j,old_intact=ro.episode_trace(i)==[labels[0],50256])
@torch.no_grad()
def physical(a,seed,text,variant):
    c=core(a,seed);ids=tuple(c.encode_text(text));b,_=recover(c._id_to_token_raw,ids);by=byte_ids(b)
    use=ids if variant.endswith('canonical') else by
    q=native(c,use) if variant.startswith('native') else span_view(c,use)[0]
    data=[]
    for i in range(2):
        before=clock(c);out=c.life.tick(c,q,hippocampal_learning_override=False);after=clock(c)
        assert [b-a for a,b in zip(before,after)]==[1,1,1]
        f=out.zone_event_frames[0]
        assert int(f.tick_id)==after[0] and torch.equal(c.life.action_context,q)
        h=c.life._last_hippo.hippo
        data.append(dict(tick=after[0],input=thash(c.life.action_context),router=thash(f.router_input),mesh=thash(f.mesh_activity),spikes=thash(f.spikes_by_zone),ca3=thash(h.ca3),ec=thash(h.ec),zones=list(map(int,f.active_zone_ids))))
    assert int(c.spiking_language_loop.total_updates)==0
    return dict(q=thash(q),rows=data,ticks=clock(c)[0])
def run(a):
    assert subprocess.check_output(['git','-C',str(a.source),'rev-parse','HEAD'],text=True).strip()==PIN
    assert not subprocess.check_output(['git','-C',str(a.source),'status','--porcelain','--untracked-files=no'],text=True).strip()
    assets={n:digest((a.assets/'data/gpt2'/n).read_bytes()) for n in ASSETS};assert assets==ASSETS
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    guard=[];phys=[]
    for seed in (71,72):
        c=core(a,seed)
        for k,p in enumerate(PREFIXES):
            for family,x,y,equiv in PAIRS:
                ids=[tuple(c.encode_text(p+s)) for s in (x,y)]
                labels=(4077,4077) if equiv else (4077,7872)
                rr=guarded(c,seed,ids,labels)
                b,_=recover(c._id_to_token_raw,ids[0]);by=byte_ids(b)
                same=guarded(c,seed,[ids[0],by],(4077,4077))
                guard.append(dict(seed=seed,prefix=k,family=family,unicode_equivalent=equiv,contrast=rr,same_bytes=same))
        for text in ('archive identifier 猫','archive identifier -7','archive identifier हाँ','archive identifier 👩‍🔬'):
            arms={v:physical(a,seed,text,v) for v in ('native_canonical','native_bytes','span_canonical','span_bytes')}
            phys.append(dict(seed=seed,text=text,arms=arms,native_equal=arms['native_canonical']==arms['native_bytes'],span_equal=arms['span_canonical']==arms['span_bytes']))
            print(seed,text,phys[-1]['native_equal'],phys[-1]['span_equal'],flush=True)
    total=sum(v['ticks'] for x in phys for v in x['arms'].values())
    with a.out.open('x') as f:json.dump(dict(source=PIN,runtime_source_sha256=runtime_source_sha256(),asset_sha256=assets,physical_ticks=total,sll_updates=0,guard=guard,physical=phys),f,indent=2,allow_nan=False);f.write('\n')
    print('done',len(guard),total)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);run(p.parse_args())
