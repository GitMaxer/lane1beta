"""Actual canonical source-role/context physical carrier with matched sham."""
import argparse,json,random
from pathlib import Path
from hashlib import sha256
import numpy as np
from ..purple_vsa2_alias_common_hkb_p140.fixture import fixture
from ..purple_vsa2_domain_alias_p139.alias import Aware
from ..purple_vsa2_context_sense_p124.sense import Compiled
from ..purple_vsa2_context_sense_p124.native import DOMAINS
from ..purple_vsa2_compositional_source_p113.native import capture
from ..purple_vsa2_alias_geometry_p143.geometry import project,carrier
from ..hmce.vsa2_projector.scoped_orientation_bank import ContextReceipt
from ..hmce.vsa2_projector.role_orientation import ASSETS
from ..blue_distributed_tangent.gram_sham import compile_sham
from ..global_merge.native_memory_response import unit
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ziwago.organism.trainer_handoff import data_sha256
SEEDS=(10791,10799)
LAYERS=("router","gate","spikes","mesh","l5")
ARMS=("stock","direct_canonical","early","spaced","late","spaced_raw","sham")
STATES=(("contact","phoned","call-contact",0),("contact","phoned","call-contact",1),
        ("naming","named","call-name",0),("naming","named","call-name",1))

def trial(core,seed,torch):
    def stimulus(t):
        return core.compute_stimulus_vec64(core.encode_text(t)).detach().float().cpu().contiguous().numpy().reshape(64).astype(float)
    def digest():return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
    core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False
    core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
    G,L,D,S,M,J,A=fixture(core);aware=Aware(Compiled(M,512,seed),A)
    qv=[];raw=[];can=[];pins=[];canonical_reference={}
    for i in range(4):
        qr=[];rr=[];cr=[]
        for j,(domain,alias,sense,direction) in enumerate(STATES):
            agent,patient=(("Selena","Lucian") if direction==0 else ("Lucian","Selena"))
            a,b=(agent,patient) if i<2 else (patient,agent)
            mid="called" if i<2 else "was "+alias+" by"
            text,v,s,h=capture(core,a,b,mid,DOMAINS[domain][i%2]+".")
            rec=ContextReceipt.from_observation("plain",h,v,s)
            r=project(G,L,D,S,J,aware,v,s,rec,expected_source=h,
                       expected_pins=(G.digest,L.digest,D.digest,S.digest,J.digest,aware.pin))
            assert r.status=="candidate_only" and r.sense==sense and r.role==int(i>=2) and not r.fact_authority
            if j in canonical_reference:assert canonical_reference[j]==r.canonical
            else:canonical_reference[j]=r.canonical
            q=stimulus(text);norm=np.linalg.norm(q)
            qr.append(q);rr.append(carrier(r.raw)*norm);cr.append(carrier(r.canonical)*norm)
            pins.append(h)
        qv.append(qr);raw.append(rr);can.append(cr)
    qv=np.asarray(qv);raw=np.asarray(raw);can=np.asarray(can)
    shaminfo=compile_sham(qv.reshape(-1,64),seed+70199);assert shaminfo is not None
    rotation,rank,dim=shaminfo;sham=can@rotation.T
    def repeat(v,n):return np.repeat(v[:,:,None,:],n,axis=2)
    def pulse(v,where):
        x=repeat(qv,12);x[:,:,where,:]=v[:,:,None,:];return x
    arrays={'stock':repeat(qv,12),'direct_canonical':repeat(can,12),'early':pulse(can,[0,1,2]),'spaced':pulse(can,[0,4,8]),'late':pulse(can,[9,10,11]),'spaced_raw':pulse(raw,[0,4,8]),'sham':pulse(sham,[0,4,8])}
    for x in arrays.values():np.testing.assert_allclose(np.linalg.norm(x,axis=-1),np.broadcast_to(np.linalg.norm(qv,axis=-1)[:,:,None],(4,4,12)),atol=1e-7,rtol=0.)
    a,b=(arrays[m].reshape(-1,64) for m in ('spaced','sham'));gram=float(np.max(abs(a@a.T-b@b.T)));fa,fb=a.astype('<f4').astype(float),b.astype('<f4').astype(float);gram32=float(np.max(abs(fa@fa.T-fb@fb.T)));assert gram<=1e-9 and gram32<=1e-6
    base=core.export_runtime_state();pin=digest()
    tr=torch.random.get_rng_state();nr=np.random.get_state();rr=random.getstate()
    clocks=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));ticks=0
    def restore():
        core.load_runtime_state(base,remove_missing_attributes=True,_transactional=False)
        torch.random.set_rng_state(tr);np.random.set_state(nr);random.setstate(rr)
        assert digest()==pin
    def run(seq):
        nonlocal ticks
        restore();result={k:[] for k in LAYERS}
        for v in seq:
            x=torch.as_tensor(v,dtype=core.moe_cortex.w_router.dtype,device=core.moe_cortex.w_router.device)
            out=core._single_tick_cortical_step(x,hippocampal_learning_override=False);f=out.zone_event_frames[-1]
            for k,t in (("router",f.router_input),("gate",out.gating_weights),("spikes",out.zone_spikes),
                        ("mesh",out.mesh_activity),("l5",out.combined_l5_drive)):
                result[k].append(t.detach().float().cpu().contiguous().numpy().reshape(-1).copy())
        assert (int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))==(clocks[0]+12,clocks[1]+12)
        ticks+=12;return {k:np.stack(v) for k,v in result.items()}
    response={}
    for mode in ARMS:
        outputs={k:[] for k in LAYERS}
        for row in arrays[mode]:
            group={k:[] for k in LAYERS}
            for seq in row:
                o=run(seq)
                for k,v in o.items():group[k].append(v)
            for k,v in group.items():outputs[k].append(v)
        response[mode]={k:np.asarray(v) for k,v in outputs.items()}
        print(seed,mode,ticks,flush=True)
    stats={}
    for mode,out in response.items():
        stats[mode]={}
        for k,r in out.items():
            z=r.reshape(4,4,-1);dp=response['direct_canonical'][k].reshape(4,4,-1)
            def classify(centres,view):
                correct=wrong=refused=0
                for row in view:
                    for j,v in enumerate(row):
                        dr=((centres-v)**2).sum(-1)
                        if (k=='spikes' and np.linalg.norm(v)<=1e-12) or np.sort(dr)[1]-np.sort(dr)[0]<=1e-12:refused+=1
                        elif int(np.argmin(dr))==j:correct+=1
                        else:wrong+=1
                return dict(correct=correct,wrong=wrong,refused=refused)
            common=classify(dp[:2].mean(0),z[2:]);own=classify(z[:2].mean(0),z[2:]);late=r[:,:,8:].reshape(4,4,-1);dlate=response['direct_canonical'][k][:,:,8:].reshape(4,4,-1);tail=classify(dlate[:2].mean(0),late[2:]);corr=[]
            for row,ref in zip(z[2:],dp[2:]):
                for a in range(4):
                    for b in range(a+1,4):
                        d=row[a]-row[b];e=ref[a]-ref[b]
                        if np.linalg.norm(d)>1e-12 and np.linalg.norm(e)>1e-12:corr.append(float(unit(d)@unit(e)))
            events=np.count_nonzero(np.linalg.norm(r[2:],axis=-1)>1e-12,axis=-1)
            stats[mode][k]=dict(**common,own=own,tail=tail,eventful_frames=int(events.sum()),eventful_queries=int(np.count_nonzero(events)),signed_median=float(np.median(corr)) if corr else None,sha256=sha256(r.astype('<f4').tobytes()).hexdigest())
    restore()
    def s(m,k):return stats[m][k]
    gate=all(s('spaced',k)['correct']>=6 and s('spaced',k)['correct']>=s('sham',k)['correct']+2 and s('spaced',k)['wrong']<=s('sham',k)['wrong'] and s('spaced',k)['correct']>s('spaced_raw',k)['correct'] for k in ('mesh','spikes')) and any(s('spaced',k)['correct']>s('early',k)['correct'] for k in ('mesh','spikes'))
    return dict(seed=seed,ticks=ticks,owner_pin=pin,source_pins=sha256("".join(pins).encode()).hexdigest(),gram=gram,native_gram=gram32,
                sham_rank=rank,sham_complement=dim,rollback_exact=True,metrics=stats,gate=bool(gate))

def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--seed",type=int,choices=SEEDS,required=True)
    a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/"data/gpt2"/f).read_bytes()).hexdigest()==h
    runtime=runtime_package_sha256(Path(__file__).resolve().parents[3])
    assert runtime==("87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71",233)
    seed=a.seed;torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation="coincidence",collect_telemetry=False)
    try:
        r=trial(core,seed,torch)
        a.out.write_text(json.dumps(dict(scope="P170_spaced_canonical_carrier",runtime=runtime,assets=ASSETS,seeds={str(seed):r}),sort_keys=True,indent=2)+"\n")
    finally:core.close()
if __name__=="__main__":main()
