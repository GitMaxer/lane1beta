"""Independent reload, exact native score replay, source proof and FIT-only solver replay."""
import argparse,json,gc
from pathlib import Path
from hashlib import sha256
import numpy as np,torch
from experiments.knowledge_core_unification.yellow.y434.calibration import state_hash,clocks,rng_pin
from experiments.knowledge_core_unification.yellow.y450.run import set_projector
from experiments.knowledge_core_unification.yellow.y467.audit import audit_read
from experiments.knowledge_core_unification.yellow.y470.audit import raw_margins
from experiments.knowledge_core_unification.yellow.y477.local_margin import solve
from experiments.knowledge_core_unification.yellow.y547.search import orientation,search,OFFSETS
from experiments.knowledge_core_unification.yellow.y442.physio_cover import unpack
from ziwago.organism.trainer_handoff import data_sha256
from experiments.knowledge_core_unification.yellow.y459.capture import fixture,make_core
from experiments.knowledge_core_unification.yellow.y553.run import DURS,gather,arrays,norm,materialize,panel_margins,MARGIN,MAX_ROUNDS

def main():
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--native-dir',type=Path,required=True);p.add_argument('--math-dir',type=Path,required=True);p.add_argument('--input',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();raw=a.input.read_bytes();x=json.loads(raw);seed=x['seed'];assert seed in (28331,28333,28337)
 if x.get('refused')=='initial_D_fit_gate':a.out.write_text(json.dumps(x));return
 capfile=a.native_dir/f'capture_{seed}_chart.json';cap=json.loads(capfile.read_text());ev=json.loads((a.native_dir/f'eval_{seed}_chart.json').read_text());w,m,sources,fits,held=fixture(seed);core,lex,chart=make_core(seed,a.assets,w,m);assert x['status']=='complete' and x['fit']==fits and x['null_offsets']==list(OFFSETS)
 out=dict(raw_sha=sha256(raw).hexdigest(),seed=seed,physical_ticks=0,score_rows=0,initial=[],rounds=[])
 try:
  core.spiking_language_loop.ensure_tokens(list(range(50257)));core.configure_online_learning(enabled=False);snap=torch.load(capfile.with_suffix('.B_rest_local.pt'),weights_only=False,map_location='cpu');core.load_runtime_state(snap,remove_missing_attributes=True);del snap;gc.collect()
  pair=torch.load(capfile.with_suffix('.ABP_local.pt'),weights_only=False,map_location='cpu');A,B=pair['A'],pair['B'];cand=torch.load(a.math_dir/f'candidate_{seed}_local.pt',weights_only=False,map_location='cpu');D=A.clone();D[:,cand['columns']]=cand['candidate_columns'];assert state_hash(core)==cap['B_rest_sha'] and data_sha256(D)==ev['seal']['direct_sha'];set_projector(core,D);pin=state_hash(core);assert x['D_rest_sha']==pin and x['D_rng_sha']==rng_pin() and x['D_clock']==list(clocks(core));del pair,cand;gc.collect();actual_stock=norm(A,B);historical_stock=float(cap['stock_update_norm']);budget=min(actual_stock,historical_stock);used=norm(A,D);inc=budget-used;assert (actual_stock,historical_stock,budget,used,inc)==(x['actual_AB_norm'],x['historical_stock_norm'],x['stock_cap'],x['original_used'],x['increment_cap'])
  held_ref={}
  def audit(docs,cases,fit,pin,arm=None):
   rr=[]
   for v,(n,c) in zip(docs,[(n,c) for n in DURS for c in cases],strict=True):
    assert v['duration']==n and v['case']==c and v['read']['fit']==fit;f=v['carrier'][0];assert f['physical_ticks']==n and f['start']==x['D_clock'] and f['end']==[z+n for z in f['start']]
    assert len(v['neutral_transport'])==n//8 and all(q['status']=='refused_source_multiplicity' for q in v['neutral_transport']);t=v['transport'][0];assert t['status']=='source_chart' and t['source']==c['source'] and t['map_sha']==chart.map_sha and t['source_pin']==next(p.qualified.packet.source_pin for k,p in zip(chart.names,chart.pins,strict=True) if k==c['source'])
    r=audit_read(v['read'],pin);r.update(raw_margins(v['read'],core,c));assert all(r[k]==vv for k,vv in v['margins'].items());out['physical_ticks']+=r['ticks'];out['score_rows']+=len(v['read']['rows']);entry=dict(id=c['id'],phase=c['phase'],duration=n,**r)
    if not fit:
     ticks=v['observed_ticks'];assert len(ticks)==r['ticks'];
     for i,z in enumerate(ticks):
      assert z['start']==[q+i for q in x['D_clock']] and z['end']==[q+i+1 for q in x['D_clock']] and z['frame']['tick']==x['D_clock'][0]+i+1;unpack(z['input']);f=z['frame'];s=unpack(f['spikes']);assert s.shape==(2,1,128) and np.isin(s,[0,1]).all();unpack(f['mesh']);unpack(f['source']);unpack(f['zone_state'])
     key=(n,c['id']);first=dict(carrier=ticks[:n],preparation=ticks[n:n+2],stock_pole=t['stock_pole']['sha'],mixed_pole=t['mixed']['sha'],first_x=v['read']['rows'][0]['x']['sha'])
     if arm=='baseline':held_ref[key]=first
     comp=held_ref[key];same=dict(carrier=first['carrier']==comp['carrier'],preparation=first['preparation']==comp['preparation'],stock_context=first['stock_pole']==comp['stock_pole'],mixed_context=first['mixed_pole']==comp['mixed_pole'],first_x=first['first_x']==comp['first_x']);assert same==v['matched_initial'];entry['matched_initial']=same;
     if not all(same.values()):out['held_physical_refusal']=True
    rr.append(entry)
   return rr
  out['initial']=audit(x['initial'],fits,True,pin);evidence={};qualified=gather(core,x['initial'],evidence);chosen=None
  for i,rr in enumerate(x['rounds']):
   assert qualified and i<MAX_ROUNDS and rr['panel']==list(evidence.values());X,y=arrays(evidence);r=solve(D.numpy(),X,y,cap=inc,qualified=True,margin=MARGIN,audit_mode='cached',seed=seed);assert r.status==rr['status'] and r.reason==rr['reason'] and r.norm==rr['norm'] and r.lower==rr['lower'] and list(r.columns)==rr['columns'];z=dict(index=i,status=r.status,reason=r.reason,norm=r.norm,lower=r.lower)
   if r.status!='fit_only_candidate':out['rounds'].append(z);break
   C=materialize(D,r);cols=list(r.columns);mar=panel_margins(C,X,y);nn=norm(C,D);total=norm(C,A);assert (mar,nn,total,data_sha256(C))==(rr['native_margins'],rr['actual_increment'],rr['total_A_norm'],rr['candidate_sha']);z.update(margins=mar,actual_increment=nn,total_A_norm=total)
   if rr.get('native_refused'):assert nn>inc+1e-8 or total>budget+1e-8 or min(mar)<MARGIN;out['rounds'].append(z);break
   set_projector(core,C);cpin=state_hash(core);z['fit']=audit(rr['fit'],fits,True,cpin);n0=len(evidence);all_ok=all(v['correct'] for v in z['fit']);assert rr['corrective_used']==(not all_ok);qualified=gather(core,rr['fit'],evidence,corrective=not all_ok);nx,ny=arrays(evidence);post=panel_margins(C,nx,ny);assert post==rr['post_margins'] and len(evidence)-n0==rr['added_evidence'];all_ok=all(v['correct'] for v in z['fit']);assert all_ok==rr['all_complete'];out['rounds'].append(z)
   if qualified and all_ok and min(post)>=MARGIN:chosen=C;chosen_cols=cols;break
   set_projector(core,D);assert state_hash(core)==pin
  assert list(evidence.values())==x['evidence'];out['evidence_rows']=len(evidence);out['selected']=x.get('selected')
  if chosen is None:assert x.get('selected') is None and not x.get('held')
  else:
   assert x['seal']['candidate_sha']==data_sha256(chosen) and x['seal']['fit_only'] and x['seal']['held_candidates_not_tuned'];assert x['selected']==len(x['rounds'])-1
   if not chosen_cols or norm(D,chosen)==0:
    assert x['held_refused']=='no_nonzero_update' and not x.get('held') and not x['attempts'];out['held_refused']=x['held_refused']
   else:
    X,y=arrays(evidence);X0=np.stack([unpack(z['x']).reshape(-1) for z in evidence.values() if z['duration']==0]);S0,s0=orientation(A,D,chosen,X0,chosen_cols,seed,budget,inc);S,attempts=search(A,D,chosen,X,chosen_cols,seed,budget,inc);assert x['controls']=={'duration0_null':s0,'all_span_null':attempts[-1]} and x['attempts']==attempts;out['attempts']=attempts
    if x.get('held_refused'):assert not s0['admitted'] or S is None;out['held_refused']=x['held_refused']
    if x.get('held'):
     assert s0['admitted'] and S is not None and x['control_seal']['candidate_sha']==data_sha256(S) and x['control_seal']['original_robust_unchanged']==data_sha256(chosen) and x['control_seal']['fit_only'];out['held']={};out['control_seal']=x['control_seal']
     for arm,W in [('baseline',D),('duration0_null',S0),('all_span_null',S),('robust',chosen)]:
      set_projector(core,W);assert data_sha256(W)==x['held'][arm]['projector_sha'];out['held'][arm]=audit(x['held'][arm]['rows'],held,False,state_hash(core),arm)
  assert bool(x.get('held_physical_refusal'))==bool(out.get('held_physical_refusal'));a.out.write_text(json.dumps(out,indent=2,allow_nan=False))
 finally:core.close()
if __name__=='__main__':main()
