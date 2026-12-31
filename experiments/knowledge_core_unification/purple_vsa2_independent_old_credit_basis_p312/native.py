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
ARMS=('learned',)
OLD_CAL=tuple((t.format(name),label)for name,label in (('quartz','white'),('obsidian','black'))for t in ('Tell me the color assigned to the {} lamp.','What is the recorded color of the lamp named {}?','The {} lamp has a color code. What is it?','Give the color for the lamp labelled {}.','The lamp designation is {}. Report the color.','What color does the {} lamp have?'))
from ..purple_vsa2_cell_margin_calibration_p290.native import HELD as SOURCE_HELD
def run(core,torch,checkpoint,reference,calibration,sourceplan,arm,basis_out):
 obj=torch.load(checkpoint,map_location='cpu',weights_only=False);base=obj['state'];pin=obj['pin'];tr=obj['torch'];nr=obj['numpy'];rr=obj['random'];del obj
 def restore():
  core.load_runtime_state(base,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(tr);np.random.set_state(nr);random.setstate(rr);assert data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))==pin
 ref=json.loads(reference.read_text())['result'];assert ref['pin']==pin and ref['arm']=='split1';prior={(r['source'],r['pos']):r['logit_sha'] for r in ref['rows']};restore();train=[(t.format(a,b),label) for a,b,label in STATES2 for t in TRAIN2];held=[(HELD2[0].format(a,b),label) for a,b,label in STATES2]+[(HELD2[1].format(b,a),label) for a,b,label in STATES2];groups=[('old',OLD,False),('oldheld',OLD_HELD,True),('oldcal',OLD_CAL,False),('new',train,False),('newheld',held,True),('calheld',[],True)];cls=type(core);colcls=type(core.moe_cortex.columns[0]);step0=colcls.step;dist0=cls._language_token_distribution;active=None;onset=False;record=[];ticks=0;plans=[];zone_map={id(col):i for i,col in enumerate(core.moe_cortex.columns)};r0=None;assert len(zone_map)==2;poolmap={id(c.pyr):i for i,c in enumerate(core.moe_cortex.columns)};neuron0=USNeuronPool.step;nsig=inspect.signature(neuron0);calibrating=False;cal=json.loads(calibration.read_text())['result'];sp=json.loads(sourceplan.read_text())['result']
 assert cal['pin']==pin and sp['pin']==pin and cal['gate'] and sha256(sourceplan.read_bytes()).hexdigest()==cal['source_plan_sha']
 plan=cal['plan'];selected=np.array(plan['cells']);assert selected.tolist()==[73,92];theta=np.array(sp['source_theta']);mu=np.array(sp['source_mu']);act=np.array(plan['drive']);assert theta.shape==(64,2) and act.shape==(4,2)
 offset=np.zeros(128,dtype=np.float32);offset[selected]=np.array(plan['offsets'],dtype=np.float32)
 if arm=='zero':offset.fill(0)
 drive=None;source_log=[];margins=[]
 def source_coordinate(text):
  ids=core.encode_text(text);v=vec(torch.nn.functional.normalize(torch.stack([core.get_vec64(i)for i in ids]).sum(0),dim=0));return np.clip((v-mu)@theta,-1.,1.)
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
  bound=nsig.bind(self,*args,**kw);bound.apply_defaults();g=bound.arguments['g_ampa'];bound.arguments['experimental_local_vth_offset']=torch.as_tensor(offset,dtype=g.dtype,device=g.device).reshape(1,-1)
  changes={}
  for name,k in [('g_ampa',0),('g_nmda',2)]:
   gg=bound.arguments[name];factor=torch.ones_like(gg)
   for j,c in enumerate(selected):factor[:,c]=1.+float(drive[k+j])
   changes[name]=dict(before=vec(gg)[selected].tolist(),after=vec(gg*factor)[selected].tolist())
   bound.arguments[name]=gg*factor
  refr=self.refr.detach().clone()>0;out=neuron0(*bound.args,**bound.kwargs)
  down=self.down_phase_mask if getattr(self,'enable_elif_metabolic_gate',False) else torch.zeros_like(refr,dtype=torch.bool);m=vec(out.v_s_pre_reset-out.theta_eff)
  margins.append(dict(source=sha256(active[1].encode()).hexdigest(),tick=int(core.moe_cortex.global_clock_tick),gain=drive.tolist(),actual_margin=m[selected].tolist(),eligible=(vec(~(refr|down))[selected]>0).tolist(),spikes=(vec(out.s)[selected]>0).tolist(),conductance=changes))
  return out
 @functools.wraps(dist0)
 def dist(self,q,prefix,pos,*args,**kw):
  nonlocal onset,r0,drive
  onset=(self is core and active is not None and active[0] in ('new','newheld') and int(pos)==0)
  if onset:
   r0=residual(active[1]);z=source_coordinate(active[1]);mix=z.copy()
   if arm=='swap':mix=z[::-1].copy()
   elif arm=='mixed':mix=np.array([[1.,-1.],[1.,1.]])@z/np.sqrt(2.)
   drive=act@mix if arm in ('learned','swap','mixed') else np.zeros(4)
   # For mixed comparator normalize by greatest physical gain if required, never beyond 0.15.
   drive=drive/max(1.,float(np.max(np.abs(drive)))/.15)
   source_log.append(dict(source=sha256(active[1].encode()).hexdigest(),coordinate=z.tolist(),drive=drive.tolist()))

  try:ret=dist0(self,q,prefix,pos,*args,**kw)
  finally:onset=False;r0=None;drive=None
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
    if g in ('old','oldheld','oldcal'):
     restore();zone_map={id(col):i for i,col in enumerate(core.moe_cortex.columns)};poolmap={id(c.pyr):i for i,c in enumerate(core.moe_cortex.columns)};active=(g,p,label,isheld);n=len(record);start=int(core.chemistry.tick)
     with core.evaluation_context():out=core.pure_neural_generate_response(p,max_tokens=2,use_ngrams=False,beam_width=1,branch_factor=1,release_adaptation=False);ticks+=int(core.chemistry.tick)-start
     active=None;del record[n:];correct=out.get('selected_surface_token_ids')==core.encode_text(label) and bool(out.get('stopped_by_learned_eos'));old.append(dict(group=g,source=sha256(p.encode()).hexdigest(),correct=correct,finish=out.get('generation_finish_reason')))
    print(arm,g,label,flush=True)
 finally:active=None;colcls.step=step0;USNeuronPool.step=neuron0;cls._language_token_distribution=dist0;restore()
 physical_records=[r for r in record if r['group']!='calheld'];metrics={k:dict(identity=stats(physical_records,k),phase=stats(physical_records,k,True),cross_condition=ccp(physical_records,k)) for k in sorted({k for r in record for k in r['values']})};receipts=[{**{k:v for k,v in r.items() if k!='values'},'value_hashes':{k:h(v) for k,v in r['values'].items()}} for r in record]
 if arm=='zero':assert all(r['baseline_parity'] for r in receipts if r['group']!='calheld')
 # Independent old-training basis (old-held NEVER fit), including both actual phases.
 oldfit=[r for r in record if r['group']=='old' and 'features'in r['values']];oldheld=[r for r in record if r['group']=='oldheld' and 'features'in r['values']];assert oldfit and oldheld
 accepted={r['source']for r in old if r['group']=='oldcal' and r['correct']};calrows=[r for r in record if r['group']=='oldcal' and r['source']in accepted and 'features'in r['values']];X=np.stack([r['values']['features']for r in oldfit]).astype(float);XA=np.stack([r['values']['features']for r in oldfit+calrows]).astype(float)
 def basis(A):
  _,sv,vh=np.linalg.svd(A,full_matrices=False);rk=int(np.sum(sv>max(sv[0]*1e-8,1e-10)));return vh[:rk],sv,rk
 B,sv,rk=basis(X);BA,sva,rka=basis(XA)
 # Local generated diagnostic features, never published; verify calibration context and pin on later use.
 import os,tempfile
 fd,tmp=tempfile.mkstemp(prefix=basis_out.name+'.',dir=basis_out.parent);os.close(fd)
 try:
  with open(tmp,'wb')as f:np.savez(f,old=B.astype('<f8'),expanded=BA.astype('<f8'),old_features=X.astype('<f8'),expanded_features=XA.astype('<f8'),owner_pin=np.array(pin),source_plan_sha=np.array(sha256(sourceplan.read_bytes()).hexdigest()),receiver_calibration_sha=np.array(sha256(calibration.read_bytes()).hexdigest()),oldcal_qualified=np.array(len(accepted)),fit_source_hashes=np.array(sorted({r['source']for r in oldfit+calrows})))
  os.replace(tmp,basis_out)
 finally:
  if os.path.exists(tmp):os.unlink(tmp)
 basis_file_sha=sha256(basis_out.read_bytes()).hexdigest()
 rng=np.random.default_rng(312);R=np.linalg.qr(rng.normal(size=(X.shape[1],rka)))[0].T
 geom={}
 for name,basis0 in [('old_null',B),('expanded_old_null',BA),('random_null',R)]:
  proj=[];norms={}
  for r in record:
   o={**r,'values':dict(r['values'])}
   if 'features'in o['values']:
    v=o['values']['features'].astype(float);w=v-basis0.T@(basis0@v);norm=float(np.linalg.norm(w)/max(np.linalg.norm(v),1e-12));norms.setdefault(r['group']+':'+str(r['pos']),[]).append(norm);o['values']['features']=w
   proj.append(o)
  geom[name]=dict(norms={k:dict(min=min(v),max=max(v),mean=float(np.mean(v)),count=len(v))for k,v in norms.items()},factor=ccp(proj,'features'),old_train_residual=float(np.linalg.norm(X-X@basis0.T@basis0)/np.linalg.norm(X)),expanded_train_residual=float(np.linalg.norm(XA-XA@basis0.T@basis0)/np.linalg.norm(XA)))
 return dict(pin=pin,arm=arm,physical_ticks=ticks,old=old,metrics=metrics,geometry=geom,old_basis_rank=rk,expanded_basis_rank=rka,basis_file_sha=basis_file_sha,oldcal_qualified=len(accepted),oldcal_feature_rows=len(calrows),expanded_basis_sha=sha256(BA.astype('<f8').tobytes()).hexdigest(),old_basis_singular_values=sv.tolist(),old_basis_sha=sha256(B.astype('<f8').tobytes()).hexdigest(),rows=receipts,plans=plans,baseline_parity=sum(r['baseline_parity']for r in receipts))
def main():
 import torch,ziwago
 from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
 p=argparse.ArgumentParser();p.add_argument('--source-plan',type=Path,required=True);p.add_argument('--basis-out',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--reference',type=Path,required=True);p.add_argument('--calibration',type=Path,required=True);p.add_argument('--candidate-root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--arm',choices=ARMS,required=True);a=p.parse_args();runtime=runtime_package_sha256(a.candidate_root);assert runtime==('537a586ebdb5c15086690c983209b98ac1017f3908178c6932cf8293003a043f',233);assert Path(ziwago.__file__).resolve().parents[1]==a.candidate_root.resolve()
 for f,h0 in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h0
 seed=11867;torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
 try:r=run(core,torch,a.checkpoint,a.reference,a.calibration,a.source_plan,a.arm,a.basis_out);a.out.write_text(json.dumps(dict(scope='P312_independent_old_credit_basis',runtime=runtime,assets=ASSETS,result=r),indent=2,sort_keys=True,allow_nan=False)+'\n')
 finally:core.close()
if __name__=='__main__':main()
