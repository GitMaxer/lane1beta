import argparse,copy,functools,json,random
from hashlib import sha256
from pathlib import Path
import numpy as np
from ..purple_vsa2_global_margin_trial_p251.native import STATES2,TRAIN2,HELD2
from ..purple_vsa2_native_acquisition_p132.native import OLD,OLD_HELD
from ..purple_vsa2_native_first_loss_p258.native import stats,ccp,vec,h
from ..hmce.vsa2_projector.role_orientation import ASSETS
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ziwago.organism.trainer_handoff import data_sha256
ARMS=('native','serial','reverse','sham')
def run(core,torch,checkpoint,arm):
 obj=torch.load(checkpoint,map_location='cpu',weights_only=False);base=obj['state'];pin=obj['pin'];tr=obj['torch'];nr=obj['numpy'];rr=obj['random'];del obj
 def restore():
  core.load_runtime_state(base,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(tr);np.random.set_state(nr);random.setstate(rr);assert data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))==pin
 restore();train=[(t.format(a,b),label) for a,b,label in STATES2 for t in TRAIN2];held=[(HELD2[0].format(a,b),label) for a,b,label in STATES2]+[(HELD2[1].format(b,a),label) for a,b,label in STATES2];groups=[('old',OLD,False),('oldheld',OLD_HELD,True),('new',train,False),('newheld',held,True)];cls=type(core);win0=cls._present_language_window;dist0=cls._language_token_distribution;active=None;onset=False;record=[];ticks=0;plans=[]
 pstrip=" .,!?;:'()[]{}"+chr(34);ach_stop={"the","a","an","to","of","in","on","is","are","was","were","and","or","for","with","that","this","it","do","can","you","what","how","why","where","when","who","tell","me","about"}
 def residual(text,x):
  ids=core.clause_content_ids(core.encode_text(text)) or core.encode_text(text)
  def analog(n):
   vs=[]
   for j,i in enumerate(ids):
    w=core.decode_token(i).strip(pstrip).lower();gain=3.5*(1+.15*j/max(1,len(ids))) if len(w)>=n and w not in ach_stop else .25;vs.append(core.get_vec64(i).to(x)*gain)
   return torch.nn.functional.normalize(torch.stack(vs).sum(0),dim=0)
  return analog(3)-analog(4)
 def unit(x):return torch.nn.functional.normalize(x,dim=-1)
 @functools.wraps(win0)
 def window(self,x,*,concepts,cortical_learning,hippocampal_learning,dwell_value_signal,min_dwell,extra_windows):
  if self is not core or active is None or not onset:return win0(self,x,concepts=concepts,cortical_learning=cortical_learning,hippocampal_learning=hippocampal_learning,dwell_value_signal=dwell_value_signal,min_dwell=min_dwell,extra_windows=extra_windows)
  assert cortical_learning is False and extra_windows==0
  group,p,label,isheld=active;xx=unit(x);y=unit(x+residual(p,x));co=float((xx.reshape(-1)@y.reshape(-1)).clamp(-1,1));
  if arm=='sham':
   rng=np.random.default_rng(int.from_bytes(sha256(p.encode()+b'P273-sham').digest()[:8],'little'));r=torch.tensor(rng.normal(size=xx.shape),dtype=xx.dtype,device=xx.device);r=unit(r-(r.reshape(-1)@xx.reshape(-1))*xx);y=unit(co*xx+max(0.,1-co*co)**.5*r)
  cues=(x,x) if arm=='native' else ((y,x) if arm=='reverse' else (x,y));life=self._require_life();outs=[]
  for i,q in enumerate(cues):outs.append(life.present(self,q,concepts=concepts,plastic_override=False,hippocampal_learning_override=hippocampal_learning,dwell_value_signal=None,dwell_min_ticks=int(life.cfg.ticks_per_token),token_event_at_start=i==0,dwell_refractory_continuation=False))
  assert all(len(w.zone_event_frames)==int(life.cfg.ticks_per_token) for w in outs);output=copy.copy(outs[-1]);output.zone_event_frames=tuple(f for w in outs for f in w.zone_event_frames);output.spike_count_window=torch.cat([w.spike_count_window for w in outs],dim=0);experts={cid:name for w in outs for cid,name in zip(w.active_expert_ids,w.active_expert_names,strict=True)};output.active_expert_ids=sorted(experts);output.active_expert_names=[experts[i] for i in output.active_expert_ids]
  for field in ('combined_spikes','combined_l5_drive','combined_formal_l5_drive','gating_weights'):
   if all(isinstance(getattr(w,field,None),torch.Tensor) for w in outs):setattr(output,field,sum(getattr(w,field) for w in outs)/len(outs))
  output.dwell_telemetry=dict(status='P273_observed_two_windows',actual_ticks=len(output.zone_event_frames));plans.append(dict(source=sha256(p.encode()).hexdigest(),cos=co,cue_hashes=[h(vec(q)) for q in cues],actual_frames=[dict(tick=int(f.tick_id),router=h(vec(f.router_input))) for f in output.zone_event_frames]));return output
 @functools.wraps(dist0)
 def dist(self,q,prefix,pos,*args,**kw):
  nonlocal onset
  onset=(self is core and active is not None and int(pos)==0)
  try:ret=dist0(self,q,prefix,pos,*args,**kw)
  finally:onset=False
  if self is not core or active is None:return ret
  ids,logits,out,l5=ret;assert len(ids)==len(logits)==50257;loop=core.spiking_language_loop;g,p,label,isheld=active;frames=tuple(out.zone_event_frames);live=bool(loop.last_spike_nonzero);values={'query':vec(q),'presented':vec(out.presented_input)}
  if live:
   values['features']=vec(loop.decoder_input(loop.last_features));mesh=[];spikes=[]
   for f in frames:
    mask=loop._final_zonal_source_mask(f);mesh.append(vec(f.mesh_activity*mask.to(f.mesh_activity.dtype)));spikes.append(vec(f.spikes_by_zone))
   values['mesh']=np.mean(mesh,axis=0);values['spikes']=np.mean(spikes,axis=0);values['phase_mesh']=np.concatenate([np.mean(block,axis=0) if len(block) else np.zeros_like(mesh[0]) for block in np.array_split(mesh,2)]);values['phase_spikes']=np.concatenate([np.mean(block,axis=0) if len(block) else np.zeros_like(spikes[0]) for block in np.array_split(spikes,2)])
  record.append(dict(group=g,source=sha256(p.encode()).hexdigest(),label=label,held=isheld,pos=int(pos),event=live,actual_ticks=len(frames),values=values,logit_sha=h(vec(logits)),frames=[dict(tick=int(f.tick_id),source=h(vec(f.mesh_final_source)),raster=h(vec(f.spikes_by_zone)),router=h(vec(f.router_input))) for f in frames]));return ret
 cls._present_language_window=window;cls._language_token_distribution=dist;old=[]
 try:
  for g,rs,isheld in groups:
   for p,label in rs:
    restore();active=(g,p,label,isheld);r=core.teacher_forced_likelihood(p,label,native_trace_diagnostics=True);ticks+=r.get('measured_physical_ticks',0);active=None
    if g in ('old','oldheld'):
     restore();active=(g,p,label,isheld);n=len(record);start=int(core.chemistry.tick)
     with core.evaluation_context():out=core.pure_neural_generate_response(p,max_tokens=2,use_ngrams=False,beam_width=1,branch_factor=1,release_adaptation=False);ticks+=int(core.chemistry.tick)-start
     active=None;del record[n:];correct=out.get('selected_surface_token_ids')==core.encode_text(label) and bool(out.get('stopped_by_learned_eos'));old.append(dict(group=g,source=sha256(p.encode()).hexdigest(),correct=correct,finish=out.get('generation_finish_reason')))
    print(arm,g,label,flush=True)
 finally:active=None;cls._present_language_window=win0;cls._language_token_distribution=dist0;restore()
 metrics={k:dict(identity=stats(record,k),phase=stats(record,k,True),cross_condition=ccp(record,k)) for k in sorted({k for r in record for k in r['values']})};receipts=[{**{k:v for k,v in r.items() if k!='values'},'value_hashes':{k:h(v) for k,v in r['values'].items()}} for r in record];return dict(pin=pin,arm=arm,physical_ticks=ticks,old=old,metrics=metrics,rows=receipts,plans=plans)
def main():
 import torch,ziwago
 from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--candidate-root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--arm',choices=ARMS,required=True);a=p.parse_args();runtime=runtime_package_sha256(a.candidate_root);assert runtime==('9b7c355e6dd7eecf17926c0991f0cb772e1e8e9815698c9daed3cf1aea39d280',233);assert Path(ziwago.__file__).resolve().parents[1]==a.candidate_root.resolve()
 for f,h0 in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h0
 seed=11867;torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
 try:r=run(core,torch,a.checkpoint,a.arm);a.out.write_text(json.dumps(dict(scope='P273_dual_view_physical',runtime=runtime,assets=ASSETS,result=r),indent=2,sort_keys=True,allow_nan=False)+'\n')
 finally:core.close()
if __name__=='__main__':main()
