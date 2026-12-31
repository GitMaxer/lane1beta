"""Independent HMT-3 full-vocab diagnostic on disposable Blue stock owners.
Controlled harmonic direction is computed from actual prompt BPE addresses;
NOT an executed HMT-2 role law, NOT text-to-text intervention. Native free
rollout captures actual post-temporal input; probe reuses that cue from frozen
owner (not the intermediate post-retrieval state). Targets enter scorer only.
"""
import argparse,json,random
from pathlib import Path
from functools import wraps
from hashlib import sha256
import numpy as np
import torch
from ziwago.core import native_causal_resonance as h
from ziwago.core import adaptive_harmonic_morphogenesis as a
from ziwago.organism import harmonic_native_probe as n
from experiments.knowledge_core_unification.blue_wave17_hypergraph.native_candidate import Flat,req,data_sha256,GenerationCase,run_native_generation_probe,scoped as source_scope
from experiments.knowledge_core_unification.blue_wave19_context_source.native_signed_reserve import prepare
from experiments.knowledge_core_unification.blue_wave17_phase_isolation.projection import scoped as phase_scope
from experiments.knowledge_core_unification.blue_wave17_native_policy.native_profiles import PROFILES

def main(seed,assets,checkpoint,stock_json,out):
    torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    rows,codes,_=prepare(seed,assets);cfg,shape,_=PROFILES['fullwindow_bank'];core=Flat(assets,workers=1,cpu_threads=1,seed=seed,integration_config=cfg,cortical_shape=shape,speech_representation='coincidence',collect_telemetry=False)
    result=dict(seed=seed,scope='controlled_actual_BPE_plane_direction_native_frozen_owner_not_HMT2_role_law',rows=[],status='running',native_ticks=0)
    def save():out.write_text(json.dumps(result,indent=2,allow_nan=False))
    try:
        core.spiking_language_loop.ensure_tokens(list(range(50257)));core.configure_online_learning(enabled=False)
        snap=torch.load(checkpoint,map_location='cpu',weights_only=False);core.load_runtime_state(snap,remove_missing_attributes=True,_transactional=False);del snap
        pin=data_sha256(core.export_runtime_state());req(pin==json.loads(stock_json.read_text())['arms']['stock']['trained_pin'],'exact disposable stock owner')
        result['frozen_pin']=pin;result['fingerprints']=[];save()
        def fp():
            snap=core.export_runtime_state()
            return dict(full=data_sha256(snap),parts={k:data_sha256(v)for k,v in snap.items()})
        before=fp()
        g=a.HarmonicGeometry.fixed();receiver=n.capture_receiver(core,g,owner_id='blue22-'+str(seed),module_to_zone=(0,1)*4)
        chosen=[r for r in rows if r['split']=='cal_form'];req(len(chosen)==4,'all predefined CAL forms')
        for i,r in enumerate(chosen):
            capture=[];orig=Flat._language_token_distribution
            @wraps(orig)
            def capture_native(self,*args,**kwargs):
                z=orig(self,*args,**kwargs)
                if self is core:capture.append(z[2].presented_input.detach().clone())
                return z
            Flat._language_token_distribution=capture_native
            try:
                with phase_scope('phase_split',seed+291,[]),source_scope(core,codes['exact'],'bound',None,[]):
                    post=run_native_generation_probe(core,[GenerationCase(r['key'],r['split'],r['prompt'],(r['answer'],))],max_tokens=3,max_physical_ticks=1500,max_seconds=300.,release_adaptation=False)
            finally:Flat._language_token_distribution=orig
            req(data_sha256(core.export_runtime_state())==pin,'free probe owner unchanged');result['native_ticks']+=post['physical_ticks']
            req(bool(capture),'actual post-temporal cue');cue=capture[0].reshape(64).float()
            f0=fp()
            with core.evaluation_context():
                ids=core.encode_text(r['prompt']);src_ids=(ids[0],ids[len(ids)//2]);table=core.vsa_encoder.compile_harmonic_microzones(src_ids,dtype=np.float64);target=core.encode_text(r['answer'])[0]
            f1=fp()
            req(f1==f0,'read-only source capture exact rollback')
            from ziwago.organism.native_runtime_adapter import capture_native_checkpoint
            anchor0=capture_native_checkpoint(core);f2=fp()
            coordinates=g.encode(table.bins);m,p=i%8,i%4;pair=coordinates[1,m,2*p:2*p+2]-coordinates[0,m,2*p:2*p+2]
            d=receiver.maps[m,p]@pair;norm=np.linalg.norm(d);req(norm>1e-12,'nonzero actual source plane')
            cap=.02*float(cue.norm());scale=min(1.,cap/norm);pair=pair*scale;d=d*scale
            action=h.PlaneAction(receiver.identity,receiver.owner,'blue-cal-'+r['key'],int(core.chemistry.tick),m,p,receiver.zones[m],pair,d,1.)
            with phase_scope('phase_split',seed+291,[]):probe=n.run_probe(core,receiver,action,cue,disposable=True,language_onset=True)
            f3=fp();anchor1=capture_native_checkpoint(core)
            result['fingerprints'].append(dict(key=r['key'],frozen=before,after_free=f0,after_source=f1,before_probe=f2,after_probe=f3,changed_parts=[k for k in f2['parts']if f2['parts'][k]!=f3['parts'][k]],canonical_anchor_equal=anchor0==anchor1));save()
            response=h.assess_probe(receiver,action,probe,target=target)
            arms=(probe.base,probe.sham,probe.plus,probe.minus);ticks=sum(len(z.frames)for z in arms);result['native_ticks']+=ticks
            result['rows'].append(dict(full_owner_equal=f2==f3,source_capture_equal=f0==f1,full_frozen_equal=f3['full']==pin,key=r['key'],source_ids=src_ids,m=m,p=p,delta_norm=float(np.linalg.norm(d)),cue_norm=float(cue.norm()),free=post['rows'][0],probe_tick_count=ticks,vocab=len(probe.base.vocabulary),status=response.status,margins=response.margins,odd=response.odd,curvature=response.curvature,local_ticks=response.local_ticks,arm_ids=[z.identity for z in arms],source_digest=sha256(table.bins.tobytes()).hexdigest(),argmax=[int(z.vocabulary[np.argmax(z.scores)])for z in arms],frame_events=[[dict(tick=f.tick,active=list(f.active_zones),zones=f.zone_spikes.tolist(),final_source=f.final_source.tolist(),activity=f.mesh_activity.tolist() if hasattr(f,'mesh_activity') else None)for f in z.frames]for z in arms]));save()
            print(seed,r['key'],response.status,ticks,'owner',f2==f3,'frozen',f3['full']==pin,flush=True)
            req(f2==f3 and f3['full']==pin,'four-arm full owner hash after source capture')

        result['status']='complete';save()
    except BaseException as e:result.update(status='failed',error=type(e).__name__+': '+str(e));save();raise
    finally:core.close()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--stock-json',type=Path,required=True);p.add_argument('--out',type=Path,required=True);x=p.parse_args();main(x.seed,x.assets,x.checkpoint,x.stock_json,x.out)
