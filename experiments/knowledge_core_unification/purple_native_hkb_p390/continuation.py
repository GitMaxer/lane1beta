"""Exposed exact matched continuation-loss replay on near-qualified HMT12 owner.
No score/target injection, forced EOS or inference masks. Uses existing bounded
physical mesh recovery budget. Different executed ticks are explicit.
"""
import argparse
from hashlib import sha256
from pathlib import Path
import functools
import random
import numpy as np
from .birth import CURRENT_COMMON
from ..purple_hmt_native_qualification_p367 import hmt3_requal as baseline
from ..purple_hmt_native_qualification_p367.birth import ASSETS,OLD,OLD_HELD,A,B,saved_json
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.organism.flat import ExternalEvaluationBackupCache
SEED=12607
PIN='3e94f03f0a721eee2d5eac2dccfc0b6b20ab3fc52c4e626bf00b061a44f8be8c'
CAPS=(0,1,2)

def sha(x):return sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()

def run(core,torch):
    owner=core.spiking_language_loop;cls=type(core);lcls=type(owner)
    ctx0=cls.evaluation_context;present0=cls._present_language_window;pred0=lcls.predict
    cache=ExternalEvaluationBackupCache();trace=[];phase=[]
    def digest():return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
    def rngpin():
        n=np.random.get_state();return (sha256(repr(random.getstate()).encode()).hexdigest(),sha(torch.random.get_rng_state()),sha256(repr((n[0],n[2:])).encode()+n[1].tobytes()).hexdigest())
    def matrices():
        out={'projector':owner.w_projector,'sdr_projection':core.vsa_encoder.w_proj,'router':core.moe_cortex.w_router,'mesh_zone':core.moe_cortex.synaptic_mesh.zone_connection_weights,'mesh_rec':core.moe_cortex.synaptic_mesh.recurrent_connection_weights}
        for i,col in enumerate(core.moe_cortex.columns):
            for name in ('w_ff','w_fb','w_rec'):
                syn=getattr(col,name)
                for key in ('w_slow','w_fast'):out[f'{i}:{name}:{key}']=getattr(syn,key)
            for key in ('w_syn','w_apical_gate'):
                if hasattr(col.dendrite,key):out[f'{i}:dendrite:{key}']=getattr(col.dendrite,key)
        return data_sha256(out)
    @functools.wraps(ctx0)
    def ctx(self,*args,**kw):
        if self is core:kw['external_backup_cache']=cache;kw['strict_content']=True
        return ctx0(self,*args,**kw)
    @functools.wraps(present0)
    def present(self,x,*args,**kw):
        out=present0(self,x,*args,**kw)
        if self is core:
            frames=tuple(out.zone_event_frames)
            masks=[owner._final_zonal_source_mask(f) for f in frames if getattr(f,'mesh_activity',None) is not None]
            source=[bool(mask.any()) for mask in masks if isinstance(mask,torch.Tensor)]
            dw=dict(getattr(out,'dwell_telemetry',{}) or {})
            trace.append({'input_sha':sha(x),'physical_frames':len(frames),'event':any(source),'recovery_windows':dw.get('recovery_windows',[]),'extra_windows':dw.get('recovery_extra_windows_used',0)})
        return out
    @functools.wraps(pred0)
    def predict(self,*args,**kw):
        scores=pred0(self,*args,**kw)
        if self is owner:phase.append({'scores_sha':sha(scores),'count':int(scores.numel()),'event':bool(owner.last_spike_nonzero),'winner':int(scores.argmax()) if scores.numel() else None})
        return scores
    pin=digest();rp=rngpin();W=matrices();assert pin==PIN
    results=[];cls.evaluation_context=ctx;cls._present_language_window=present;lcls.predict=predict
    try:
        for group,cases in [('old',OLD+OLD_HELD),('monitor',A),('confirmation',B)]:
            for prompt,target in cases:
                for cap in CAPS:
                    assert digest()==pin and rngpin()==rp and matrices()==W
                    phase.clear();trace.clear();start=int(core.chemistry.tick)
                    with core.evaluation_context():
                        resp=core.pure_neural_generate_response(prompt,max_tokens=2,use_ngrams=False,beam_width=1,branch_factor=1,release_adaptation=False,mesh_recovery_extra_windows=cap)
                        ticks=int(core.chemistry.tick)-start
                    assert digest()==pin and rngpin()==rp and matrices()==W
                    actual=resp.get('selected_surface_token_ids',[]);expected=core.encode_text(target);eos=bool(resp.get('stopped_by_learned_eos'))
                    row=dict(group=group,source=sha256(prompt.encode()).hexdigest(),cap=cap,expected=expected,actual=actual,eos=eos,correct=actual==expected and eos,content_exact=actual==expected,finish=resp.get('generation_finish_reason'),physical_ticks=ticks,recovery=resp.get('mesh_recovery',{}),score_trace=list(phase),window_trace=list(trace))
                    results.append(row);print(group,cap,row['content_exact'],eos,row['finish'],ticks,flush=True)
    finally:cls.evaluation_context=ctx0;cls._present_language_window=present0;lcls.predict=pred0;cache.close()
    return {'scope':'exposed same-seed continuation diagnosis only','runtime':CURRENT_COMMON,'seed':SEED,'state_pin':pin,'global_cortical_W':W,'global_cortical_W_exact':matrices()==W,'physical_ticks':sum(x['physical_ticks'] for x in results),'results':results}

def main():
    import torch,ziwago
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();assert runtime_package_sha256(a.root)==CURRENT_COMMON and Path(ziwago.__file__).resolve().parents[1]==a.root.resolve()
    for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
    torch.set_num_threads(1);random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED);c=Flat(a.assets,workers=1,cpu_threads=1,seed=SEED,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:
        old=baseline.run(c,torch,SEED,'exposed_reproduction');assert old['final_pin']==PIN
        result=run(c,torch);result['birth_reproduction']=old;result['physical_ticks_including_birth']=result['physical_ticks']+old['physical_ticks'];saved_json(a.out,result)
    finally:c.close()
if __name__=='__main__':main()
