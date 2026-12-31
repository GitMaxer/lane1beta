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
ARMS=('zero','heterogeneous','swap','uniform')
from ..purple_vsa2_cell_margin_calibration_p290.native import HELD as SOURCE_HELD
def run(core,torch,checkpoint,reference,calibration,arm):
 obj=torch.load(checkpoint,map_location='cpu',weights_only=False);base=obj['state'];pin=obj['pin'];tr=obj['torch'];nr=obj['numpy'];rr=obj['random'];del obj
 def restore():
  core.load_runtime_state(base,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(tr);np.random.set_state(nr);random.setstate(rr);assert data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))==pin
 ref=json.loads(reference.read_text())['result'];assert ref['pin']==pin and ref['arm']=='split1';prior={(r['source'],r['pos']):r['logit_sha'] for r in ref['rows']};restore();train=[(t.format(a,b),label) for a,b,label in STATES2 for t in TRAIN2];held=[(HELD2[0].format(a,b),label) for a,b,label in STATES2]+[(HELD2[1].format(b,a),label) for a,b,label in STATES2];groups=[('old',OLD,False),('oldheld',OLD_HELD,True),('new',train,False),('newheld',held,True),('calheld',[(x,'white')for x in SOURCE_HELD],True)];cls=type(core);colcls=type(core.moe_cortex.columns[0]);step0=colcls.step;dist0=cls._language_token_distribution;active=None;onset=False;record=[];ticks=0;plans=[];zone_map={id(col):i for i,col in enumerate(core.moe_cortex.columns)};r0=None;assert len(zone_map)==2;poolmap={id(c.pyr):i for i,c in enumerate(core.moe_cortex.columns)};neuron0=USNeuronPool.step;nsig=inspect.signature(neuron0);calibrating=False;cal=json.loads(calibration.read_text())['result'];assert cal['pin']==pin and cal['gate'] and cal['exact_replay'];offset=np.array(cal['offsets'],dtype=np.float32);selected=np.array(cal['selected_cells']);assert offset.shape==(128,) and len(selected)>=2 and np.max(np.abs(offset))<=.25
 if arm=='zero':offset.fill(0)
 elif arm=='swap':offset[selected]=np.roll(offset[selected],1)
 elif arm=='uniform':offset.fill(cal['uniform'])
 offset_pin=sha256(offset.astype('<f4').tobytes()).hexdigest()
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
  x=bound.arguments['x_ff'];assert x.ndim==2 and x.shape[0]==1;xx=unit(x);scale=x.norm(dim=-1,keepdim=True);y=unit(x+r0.to(x)*scale);co=float((xx.reshape(-1)@y.reshape(-1)).clamp(-1,1));change=(zone==1)
  new=y*scale if change else x
  bound.arguments['x_ff']=new;plans.append(dict(source=sha256(active[1].encode()).hexdigest(),tick=int(core.moe_cortex.global_clock_tick),zone=zone,base=h(vec(x)),sent=h(vec(new)),norm_before=float(x.norm()),norm_after=float(new.norm()),chord2=float((new-x).square().sum()),full_chord2=float((unit(x+r0.to(x)*scale)*scale-x).square().sum())))
  return step0(*bound.args,**bound.kwargs)
 @functools.wraps(neuron0)
 def neuron(self,*args,**kw):
  zone=poolmap.get(id(self));observed=active is not None and onset and zone==1
  if not observed or arm=='zero':return neuron0(self,*args,**kw)
  bound=nsig.bind(self,*args,**kw);bound.apply_defaults();g=bound.arguments['g_ampa'];bound.arguments['experimental_local_vth_offset']=torch.as_tensor(offset,dtype=g.dtype,device=g.device).reshape(1,-1);return neuron0(*bound.args,**bound.kwargs)
 @functools.wraps(dist0)
 def dist(self,q,prefix,pos,*args,**kw):
  nonlocal onset,r0
  onset=(self is core and active is not None and int(pos)==0)
  if onset:r0=residual(active[1])
  try:ret=dist0(self,q,prefix,pos,*args,**kw)
  finally:onset=False;r0=None
  if self is not core or active is None:return ret
  ids,logits,out,l5=ret;assert len(ids)==len(logits)==50257;loop=core.spiking_language_loop;g,p,label,isheld=active;frames=tuple(out.zone_event_frames);live=bool(loop.last_spike_nonzero);source=sha256(p.encode()).hexdigest();values={'query':vec(q),'presented':vec(out.presented_input)}
  if live:
   values['features']=vec(loop.decoder_input(loop.last_features));mesh=[];spikes=[]
   for f in frames:
    mask=loop._final_zonal_source_mask(f);mesh.append(vec(f.mesh_activity*mask.to(f.mesh_activity.dtype)));spikes.append(vec(f.spikes_by_zone))
   values['mesh']=np.mean(mesh,axis=0);values['spikes']=np.mean(spikes,axis=0);values['zone0']=np.mean([vec(f.spikes_by_zone[0]) for f in frames],axis=0);values['zone1']=np.mean([vec(f.spikes_by_zone[1]) for f in frames],axis=0)
  record.append(dict(group=g,source=source,label=label,held=isheld,pos=int(pos),event=live,actual_ticks=len(frames),values=values,logit_sha=h(vec(logits)),baseline_parity=h(vec(logits))==prior.get((source,int(pos))),frames=[dict(tick=int(f.tick_id),source=h(vec(f.mesh_final_source)),raster=h(vec(f.spikes_by_zone)),router=h(vec(f.router_input)),afferents=h(vec(f.zone_afferents)),zone1_indices=torch.nonzero(f.spikes_by_zone[1,0]>0).flatten().tolist(),zone_source=[dict(zone=z,spikes=int(torch.count_nonzero(f.spikes_by_zone[z])),final_count=int(torch.count_nonzero(f.mesh_final_source==z)),mass=float(f.mesh_activity[f.mesh_final_source==z].sum()),weight=float(f.zone_weights[z]),afferent_norm=float(f.zone_afferents[z].norm())) for z in range(len(f.zone_weights))],recurrent_count=int(torch.count_nonzero(f.mesh_final_source==-2)),inactive_count=int(torch.count_nonzero(f.mesh_final_source==-1))) for f in frames]));return ret
 colcls.step=colstep;USNeuronPool.step=neuron;cls._language_token_distribution=dist;old=[]
 try:
  for g,rs,isheld in groups:
   for p,label in rs:
    restore();zone_map={id(col):i for i,col in enumerate(core.moe_cortex.columns)};poolmap={id(c.pyr):i for i,c in enumerate(core.moe_cortex.columns)};active=(g,p,label,isheld);r=core.teacher_forced_likelihood(p,label,native_trace_diagnostics=True);ticks+=r.get('measured_physical_ticks',0);active=None
    if g in ('old','oldheld'):
     restore();zone_map={id(col):i for i,col in enumerate(core.moe_cortex.columns)};poolmap={id(c.pyr):i for i,c in enumerate(core.moe_cortex.columns)};active=(g,p,label,isheld);n=len(record);start=int(core.chemistry.tick)
     with core.evaluation_context():out=core.pure_neural_generate_response(p,max_tokens=2,use_ngrams=False,beam_width=1,branch_factor=1,release_adaptation=False);ticks+=int(core.chemistry.tick)-start
     active=None;del record[n:];correct=out.get('selected_surface_token_ids')==core.encode_text(label) and bool(out.get('stopped_by_learned_eos'));old.append(dict(group=g,source=sha256(p.encode()).hexdigest(),correct=correct,finish=out.get('generation_finish_reason')))
    print(arm,g,label,flush=True)
 finally:active=None;colcls.step=step0;USNeuronPool.step=neuron0;cls._language_token_distribution=dist0;restore()
 physical_records=[r for r in record if r['group']!='calheld'];metrics={k:dict(identity=stats(physical_records,k),phase=stats(physical_records,k,True),cross_condition=ccp(physical_records,k)) for k in sorted({k for r in record for k in r['values']})};receipts=[{**{k:v for k,v in r.items() if k!='values'},'value_hashes':{k:h(v) for k,v in r['values'].items()}} for r in record]
 if arm=='zero':assert all(r['baseline_parity'] for r in receipts if r['group']!='calheld')
 held_patterns=[tuple(r['frames'][0]['zone1_indices']) for r in receipts if r['group']=='calheld' and r['pos']==0];return dict(pin=pin,arm=arm,physical_ticks=ticks,offset_pin=offset_pin,offset_nonzero=int(np.count_nonzero(offset)),held_actual_patterns=[list(x)for x in held_patterns],held_actual_distinct=len(set(held_patterns)),old=old,metrics=metrics,rows=receipts,plans=plans,baseline_parity=sum(r['baseline_parity'] for r in receipts))
def main():
 import torch,ziwago
 from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--reference',type=Path,required=True);p.add_argument('--calibration',type=Path,required=True);p.add_argument('--candidate-root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--arm',choices=ARMS,required=True);a=p.parse_args();runtime=runtime_package_sha256(a.candidate_root);assert runtime==('537a586ebdb5c15086690c983209b98ac1017f3908178c6932cf8293003a043f',233);assert Path(ziwago.__file__).resolve().parents[1]==a.candidate_root.resolve()
 for f,h0 in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h0
 seed=11867;torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
 try:r=run(core,torch,a.checkpoint,a.reference,a.calibration,a.arm);a.out.write_text(json.dumps(dict(scope='P293_heterogeneous_cell_physiology',runtime=runtime,assets=ASSETS,result=r),indent=2,sort_keys=True,allow_nan=False)+'\n')
 finally:core.close()
if __name__=='__main__':main()
