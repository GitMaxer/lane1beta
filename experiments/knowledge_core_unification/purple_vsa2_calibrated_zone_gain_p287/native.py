import argparse,functools,json,random,inspect
from hashlib import sha256
from pathlib import Path
import numpy as np
from ..purple_vsa2_global_margin_trial_p251.native import STATES2,TRAIN2,HELD2
from ..purple_vsa2_native_acquisition_p132.native import OLD,OLD_HELD
from ..purple_vsa2_native_first_loss_p258.native import stats,ccp,vec,h
from ..hmce.vsa2_projector.role_orientation import ASSETS
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.core.neuron import USNeuronPool
ARMS=('native','local','local_residual','local_sham')
CALIBRATION=('The forest is calm. Describe the observation.','A small display has a status. Identify it.','A sample contains a mark. Report the record.','The object has a property. Identify the property.','A corridor contains two items. State the situation.','The panel is in the room. Report the record.')
def run(core,torch,checkpoint,reference,arm):
 obj=torch.load(checkpoint,map_location='cpu',weights_only=False);base=obj['state'];pin=obj['pin'];tr=obj['torch'];nr=obj['numpy'];rr=obj['random'];del obj
 def restore():
  core.load_runtime_state(base,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(tr);np.random.set_state(nr);random.setstate(rr);assert data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))==pin
 ref=json.loads(reference.read_text())['seeds']['11867'];assert ref['pin']==pin;prior={(r['source'],r['pos']):r['logit_sha'] for r in ref['rows']};restore();train=[(t.format(a,b),label) for a,b,label in STATES2 for t in TRAIN2];held=[(HELD2[0].format(a,b),label) for a,b,label in STATES2]+[(HELD2[1].format(b,a),label) for a,b,label in STATES2];groups=[('old',OLD,False),('oldheld',OLD_HELD,True),('new',train,False),('newheld',held,True)];cls=type(core);colcls=type(core.moe_cortex.columns[0]);step0=colcls.step;dist0=cls._language_token_distribution;active=None;onset=False;record=[];ticks=0;plans=[];zone_map={id(col):i for i,col in enumerate(core.moe_cortex.columns)};r0=None;assert len(zone_map)==2;poolmap={id(c.pyr):i for i,c in enumerate(core.moe_cortex.columns)};neuron0=USNeuronPool.step;nsig=inspect.signature(neuron0);calibrating=False;cal_margins=[];shift=0.;cal_ticks=0
 pstrip=" .,!?;:'()[]{}"+chr(34);ach_stop={"the","a","an","to","of","in","on","is","are","was","were","and","or","for","with","that","this","it","do","can","you","what","how","why","where","when","who","tell","me","about"}
 def residual(text):
  ids=core.clause_content_ids(core.encode_text(text)) or core.encode_text(text)
  def analog(n):
   vs=[]
   for j,i in enumerate(ids):
    w=core.decode_token(i).strip(pstrip).lower();gain=3.5*(1+.15*j/max(1,len(ids))) if len(w)>=n and w not in ach_stop else .25;vs.append(core.get_vec64(i)*gain)
   return torch.nn.functional.normalize(torch.stack(vs).sum(0),dim=0)
  return analog(3)-analog(4)
 def unit(x):return torch.nn.functional.normalize(x,dim=-1)
 @functools.wraps(step0)
 def colstep(self,*args,**kw):
  zone=zone_map.get(id(self))
  if zone is None or active is None or not onset:return step0(self,*args,**kw)
  bound=inspect.signature(step0).bind(self,*args,**kw);bound.apply_defaults();assert bound.arguments['learn'] is False
  x=bound.arguments['x_ff'];assert x.ndim==2 and x.shape[0]==1;xx=unit(x);scale=x.norm(dim=-1,keepdim=True);y=unit(x+r0.to(x)*scale);co=float((xx.reshape(-1)@y.reshape(-1)).clamp(-1,1));change=(not calibrating and arm in ('local_residual','local_sham') and zone==1)
  if change and arm=='local_sham':
   rng=np.random.default_rng(int.from_bytes(sha256(active[1].encode()+b'P287-sham').digest()[:8],'little'));u=torch.tensor(rng.normal(size=xx.shape),dtype=xx.dtype,device=xx.device);u=unit(u-(u.reshape(-1)@xx.reshape(-1))*xx);y=unit(co*xx+max(0.,1-co*co)**.5*u)
  new=y*scale if change else x
  bound.arguments['x_ff']=new;plans.append(dict(source=sha256(active[1].encode()).hexdigest(),tick=int(core.moe_cortex.global_clock_tick),zone=zone,base=h(vec(x)),sent=h(vec(new)),norm_before=float(x.norm()),norm_after=float(new.norm()),chord2=float((new-x).square().sum()),full_chord2=float((unit(x+r0.to(x)*scale)*scale-x).square().sum())))
  return step0(*bound.args,**bound.kwargs)
 @functools.wraps(neuron0)
 def neuron(self,*args,**kw):
  zone=poolmap.get(id(self));observed=active is not None and onset and zone==1
  if not observed:return neuron0(self,*args,**kw)
  bound=nsig.bind(self,*args,**kw);bound.apply_defaults();refr=self.refr.detach().clone()
  if not calibrating and arm!='native':bound.arguments['vth_shift']=float(bound.arguments['vth_shift'])+shift
  out=neuron0(*bound.args,**bound.kwargs)
  if calibrating:
   down=self.down_phase_mask if getattr(self,'enable_elif_metabolic_gate',False) else torch.zeros_like(refr,dtype=torch.bool);mask=(refr<=0)&(~down);cal_margins.extend(vec((out.v_s_pre_reset-out.theta_eff)[mask]).tolist())
  return out
 @functools.wraps(dist0)
 def dist(self,q,prefix,pos,*args,**kw):
  nonlocal onset,r0
  onset=(self is core and active is not None and int(pos)==0)
  if onset:r0=residual(active[1])
  try:ret=dist0(self,q,prefix,pos,*args,**kw)
  finally:onset=False;r0=None
  if self is not core or active is None or calibrating:return ret
  ids,logits,out,l5=ret;assert len(ids)==len(logits)==50257;loop=core.spiking_language_loop;g,p,label,isheld=active;frames=tuple(out.zone_event_frames);live=bool(loop.last_spike_nonzero);source=sha256(p.encode()).hexdigest();values={'query':vec(q),'presented':vec(out.presented_input)}
  if live:
   values['features']=vec(loop.decoder_input(loop.last_features));mesh=[];spikes=[]
   for f in frames:
    mask=loop._final_zonal_source_mask(f);mesh.append(vec(f.mesh_activity*mask.to(f.mesh_activity.dtype)));spikes.append(vec(f.spikes_by_zone))
   values['mesh']=np.mean(mesh,axis=0);values['spikes']=np.mean(spikes,axis=0);values['zone0']=np.mean([vec(f.spikes_by_zone[0]) for f in frames],axis=0);values['zone1']=np.mean([vec(f.spikes_by_zone[1]) for f in frames],axis=0)
  record.append(dict(group=g,source=source,label=label,held=isheld,pos=int(pos),event=live,actual_ticks=len(frames),values=values,logit_sha=h(vec(logits)),baseline_parity=h(vec(logits))==prior.get((source,int(pos))),frames=[dict(tick=int(f.tick_id),source=h(vec(f.mesh_final_source)),raster=h(vec(f.spikes_by_zone)),router=h(vec(f.router_input)),afferents=h(vec(f.zone_afferents)),zone_source=[dict(zone=z,spikes=int(torch.count_nonzero(f.spikes_by_zone[z])),final_count=int(torch.count_nonzero(f.mesh_final_source==z)),mass=float(f.mesh_activity[f.mesh_final_source==z].sum()),weight=float(f.zone_weights[z]),afferent_norm=float(f.zone_afferents[z].norm())) for z in range(len(f.zone_weights))],recurrent_count=int(torch.count_nonzero(f.mesh_final_source==-2)),inactive_count=int(torch.count_nonzero(f.mesh_final_source==-1))) for f in frames]));return ret
 colcls.step=colstep;USNeuronPool.step=neuron;cls._language_token_distribution=dist;old=[]
 try:
  calibrating=True
  for prompt in CALIBRATION:
   restore();zone_map={id(col):i for i,col in enumerate(core.moe_cortex.columns)};poolmap={id(c.pyr):i for i,c in enumerate(core.moe_cortex.columns)};active=('calibration',prompt,'white',False);r=core.teacher_forced_likelihood(prompt,'white',native_trace_diagnostics=True);cal_ticks+=r.get('measured_physical_ticks',0);active=None
  assert len(cal_margins)>0;raw_shift=max(0.,-float(np.quantile(cal_margins,.99)));shift=min(.25,raw_shift);calibrating=False;plans.clear();print(arm,'calibration',len(cal_margins),shift,flush=True)
  for g,rs,isheld in groups:
   for p,label in rs:
    restore();zone_map={id(col):i for i,col in enumerate(core.moe_cortex.columns)};poolmap={id(c.pyr):i for i,c in enumerate(core.moe_cortex.columns)};active=(g,p,label,isheld);r=core.teacher_forced_likelihood(p,label,native_trace_diagnostics=True);ticks+=r.get('measured_physical_ticks',0);active=None
    if g in ('old','oldheld'):
     restore();zone_map={id(col):i for i,col in enumerate(core.moe_cortex.columns)};poolmap={id(c.pyr):i for i,c in enumerate(core.moe_cortex.columns)};active=(g,p,label,isheld);n=len(record);start=int(core.chemistry.tick)
     with core.evaluation_context():out=core.pure_neural_generate_response(p,max_tokens=2,use_ngrams=False,beam_width=1,branch_factor=1,release_adaptation=False);ticks+=int(core.chemistry.tick)-start
     active=None;del record[n:];correct=out.get('selected_surface_token_ids')==core.encode_text(label) and bool(out.get('stopped_by_learned_eos'));old.append(dict(group=g,source=sha256(p.encode()).hexdigest(),correct=correct,finish=out.get('generation_finish_reason')))
    print(arm,g,label,flush=True)
 finally:active=None;colcls.step=step0;USNeuronPool.step=neuron0;cls._language_token_distribution=dist0;restore()
 metrics={k:dict(identity=stats(record,k),phase=stats(record,k,True),cross_condition=ccp(record,k)) for k in sorted({k for r in record for k in r['values']})};receipts=[{**{k:v for k,v in r.items() if k!='values'},'value_hashes':{k:h(v) for k,v in r['values'].items()}} for r in record]
 if arm=='native':assert all(r['baseline_parity'] for r in receipts)
 return dict(pin=pin,arm=arm,physical_ticks=ticks+cal_ticks,calibration_ticks=cal_ticks,calibration_count=len(cal_margins),calibration_quantile99=float(np.quantile(cal_margins,.99)),shift=shift,old=old,metrics=metrics,rows=receipts,plans=plans,baseline_parity=sum(r['baseline_parity'] for r in receipts))
def main():
 import torch,ziwago
 from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--reference',type=Path,required=True);p.add_argument('--candidate-root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--arm',choices=ARMS,required=True);a=p.parse_args();runtime=runtime_package_sha256(a.candidate_root);assert runtime==('9b7c355e6dd7eecf17926c0991f0cb772e1e8e9815698c9daed3cf1aea39d280',233);assert Path(ziwago.__file__).resolve().parents[1]==a.candidate_root.resolve()
 for f,h0 in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h0
 seed=11867;torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
 try:r=run(core,torch,a.checkpoint,a.reference,a.arm);a.out.write_text(json.dumps(dict(scope='P287_calibrated_zone_gain',runtime=runtime,assets=ASSETS,result=r),indent=2,sort_keys=True,allow_nan=False)+'\n')
 finally:core.close()
if __name__=='__main__':main()
