import argparse,json,random
from hashlib import sha256
from pathlib import Path
import numpy as np
from ..purple_vsa2_alias_common_hkb_p140.fixture import fixture
from ..purple_vsa2_domain_alias_p139.alias import Aware
from ..purple_vsa2_context_sense_p124.sense import Compiled
from ..purple_vsa2_context_sense_p124.native import DOMAINS
from ..purple_vsa2_compositional_source_p113.native import capture
from ..purple_vsa2_alias_geometry_p143.geometry import project,carrier
from ..hmce.vsa2_projector.scoped_orientation_bank import ContextReceipt
from ..hmce.vsa2_projector.role_orientation import ASSETS
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ziwago.organism.trainer_handoff import data_sha256
SEEDS=(10817,10819)
COUNT=('supra_count','refractory_blocked_supra_count','refractory_expiring_supra_count','metabolic_blocked_supra_count','emitted_supra_count','qualifying_count','other_supra_blocker_count')
PHYS=('ca_after_mean','atp_after_mean','ahp_used_mean')
def run(core,seed,torch):
    core.learning_enabled=False;core.life.learning_enabled=False;core.life.training_active=False;core.spiking_language_loop.learning_enabled=False;core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
    G,L,D,S,M,J,A=fixture(core);aware=Aware(Compiled(M,512,seed),A);pins=(G.digest,L.digest,D.digest,S.digest,J.digest,aware.pin)
    stimuli=[]
    for domain,alias in (('contact','phoned'),('naming','named')):
        text,v,sp,h=capture(core,'Lucian','Selena','was '+alias+' by',DOMAINS[domain][1]+'.');r=project(G,L,D,S,J,aware,v,sp,ContextReceipt.from_observation('plain',h,v,sp),expected_source=h,expected_pins=pins);assert r.status=='candidate_only' and not r.fact_authority
        q=core.compute_stimulus_vec64(core.encode_text(text)).detach().float().cpu().contiguous().numpy().reshape(64).astype(float);c=carrier(r.canonical)*np.linalg.norm(q);stimuli.append((h,q,c))
    def digest():return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
    base=core.export_runtime_state();pin=digest();tr=torch.random.get_rng_state();nr=np.random.get_state();rr=random.getstate();clocks=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));ticks=0
    def restore():
        core.load_runtime_state(base,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(tr);np.random.set_state(nr);random.setstate(rr);assert digest()==pin
    def trial(seq,flag):
        nonlocal ticks
        restore();records=[];hashes=[]
        for i,v in enumerate(seq):
            x=torch.as_tensor(v,dtype=core.moe_cortex.w_router.dtype,device=core.moe_cortex.w_router.device);out=core.life.tick(core,x,token_event=True,hippocampal_learning_override=False,capture_refractory_dwell=flag);f=out.zone_event_frames[-1]
            h=sha256()
            for t in (f.spikes_by_zone,f.mesh_winner_zones,f.mesh_final_source,f.mesh_activity,out.combined_l5_drive):h.update(t.detach().cpu().contiguous().numpy().tobytes())
            hashes.append(h.hexdigest());raw=int(f.spikes_by_zone.count_nonzero());zonal=int((f.mesh_final_source>=0).sum());recur=int((f.mesh_final_source==-2).sum());absent=int((f.mesh_final_source==-1).sum());prop=int((f.mesh_winner_zones>=0).sum());r=dict(tick=i,active=bool(np.linalg.norm(v)),spikes=raw,zonal=zonal,recurrent=recur,absent=absent,proposed=prop,mesh_norm=float(f.mesh_activity.norm()),phase=str(core.chemistry.phase))
            if flag:
                rows=f.refractory_dwell_by_zone or {};valid=[]
                for cid in f.active_zone_ids:
                    a=rows.get(cid,rows.get(str(cid)));assert a and a['tick_id']==f.tick_id and a['valid'];valid.append(a)
                r.update({k:sum(int(a[k]) for a in valid) for k in COUNT});r.update({k:float(np.mean([a[k] for a in valid])) if all(k in a for a in valid) else None for k in PHYS})
            records.append(r)
        n=len(seq);assert (int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))==(clocks[0]+n,clocks[1]+n);ticks+=n;return records,hashes,digest()
    h,q,c=stimuli[0];seq=np.repeat(c[None,:],8,axis=0);_,a,pa=trial(seq,False);_,b,pb=trial(seq,True);assert a==b and pa==pb
    results=[]
    for h,q,c in stimuli:
        zero=np.zeros_like(c);r=lambda v,n:np.repeat(v[None,:],n,axis=0)
        arms={'raw32':r(q,32),'canonical32':r(c,32),'burst8':np.concatenate((r(c,8),r(zero,24))), 'rest4x2':np.concatenate((r(c,4),r(zero,12),r(c,4),r(zero,12)))}
        for mode,seq in arms.items():
            rows,_,_=trial(seq,True);active=[x for x in rows if x['active']];late=rows[8:];silent=[x for x in late if x['spikes']==0];summary=dict(source=h,mode=mode,spike_frames=sum(x['spikes']>0 for x in rows),zonal_frames=sum(x['zonal']>0 for x in rows),late_silent=len(silent),late_no_supra=sum(x['supra_count']==0 for x in silent),late_refractory=sum(x['refractory_blocked_supra_count']>0 for x in silent),late_metabolic=sum(x['metabolic_blocked_supra_count']>0 for x in silent),active_spikes=sum(x['spikes'] for x in active),active_zonal=sum(x['zonal'] for x in active),recurrent_only=sum(x['spikes']>0 and x['zonal']==0 and x['recurrent']>0 for x in rows),rows=rows);results.append(summary);print(seed,mode,{k:v for k,v in summary.items() if k!='rows'},flush=True)
    restore();return dict(seed=seed,ticks=ticks,rollback=True,telemetry_parity=True,results=results)
def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
    runtime=runtime_package_sha256(Path(__file__).resolve().parents[3]);assert runtime==('87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71',233)
    torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    core=Flat(a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:r=run(core,a.seed,torch);a.out.write_text(json.dumps(dict(scope='P174_event_physiology',runtime=runtime,assets=ASSETS,seeds={str(a.seed):r}),indent=2,sort_keys=True,allow_nan=False)+'\n')
    finally:core.close()
if __name__=='__main__':main()
