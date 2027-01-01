"""Y547 strict matched control repair, frozen Y530 candidate; first held evaluation if eligible."""
import argparse,json,gc
from pathlib import Path
from contextlib import contextmanager
from functools import wraps
from hashlib import sha256
import numpy as np,torch
from experiments.knowledge_core_unification.yellow.y427.native_adapter import scoped,packed
from experiments.knowledge_core_unification.yellow.y434.calibration import state_hash,clocks,rng_pin
from experiments.knowledge_core_unification.yellow.y442.physio_cover import unpack
from experiments.knowledge_core_unification.yellow.y450.run import read,set_projector
from experiments.knowledge_core_unification.yellow.y467.adapter import frame
from experiments.knowledge_core_unification.yellow.y470.audit import raw_margins
from ziwago.organism.trainer_handoff import data_sha256
from experiments.knowledge_core_unification.yellow.y459.capture import fixture,make_core,route
from experiments.knowledge_core_unification.yellow.y482.run import PROMPT
from experiments.knowledge_core_unification.yellow.y530.run import carrier,norm,panel_margins,DURS
from experiments.knowledge_core_unification.yellow.y547.search import orientation,search,OFFSETS,DRIFT,NORM_TOL,FP64_NULL_TOL,GRAM_TOL,native_scores

@contextmanager
def observed_ticks(core,log):
 tick=core.life.tick
 @wraps(tick)
 def observed(*a,**kw):
  x=a[1] if len(a)>1 else kw['x'];start=clocks(core);p=packed(x);o=tick(*a,**kw);fs=[frame(f) for f in o.zone_event_frames];assert len(fs)==1 and fs[0]['tick']==start[0]+1 and clocks(core)==(start[0]+1,start[1]+1)
  log.append(dict(start=start,end=clocks(core),input=p,frame=fs[0]));return o
 with scoped(core.life,'tick',observed):yield

def main():
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--owner',type=Path,required=True);p.add_argument('--prior',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();seed=28163;capfile=a.owner/f'capture_{seed}_chart.json';cap=json.loads(capfile.read_text());ev=json.loads((a.owner/f'eval_{seed}_chart.json').read_text());raw=(a.prior/'robust.json').read_bytes();prior=json.loads(raw);assert prior['status']=='complete' and prior['held_refused']=='matched_control_not_qualified' and not prior.get('held') and prior['seal']['candidate_sha']=='46e2f35f06329fb90373d719e412b490ded98a67041c910c7ba923a806fb6985' and prior['controls']['all_span_null']['status']=='refused_sham_precision';w,m,sources,fits,held=fixture(seed);core,lex,chart=make_core(seed,a.assets,w,m)
 x=dict(seed=seed,scope='FIT-only finite deterministic first-passing null orientation search; frozen Y530 candidate, strict unchanged FP32 score drift and norm/argmax, independent held only after control seal',prior_raw_sha=sha256(raw).hexdigest(),prior_seal=prior['seal'],prior_control=prior['controls']['all_span_null'],offsets=OFFSETS,thresholds=dict(drift=DRIFT,norm_tol=NORM_TOL,fp64_null=FP64_NULL_TOL,gram=GRAM_TOL),status='running',attempts=[])
 def save():a.out.write_text(json.dumps(x,allow_nan=False))
 try:
  core.spiking_language_loop.ensure_tokens(list(range(50257)));core.configure_online_learning(enabled=False);snap=torch.load(capfile.with_suffix('.B_rest_local.pt'),weights_only=False,map_location='cpu');core.load_runtime_state(snap,remove_missing_attributes=True);del snap;gc.collect()
  pair=torch.load(capfile.with_suffix('.ABP_local.pt'),weights_only=False,map_location='cpu');A,B=pair['A'],pair['B'];cand=torch.load(a.owner/f'candidate_{seed}_local.pt',weights_only=False,map_location='cpu');D=A.clone();D[:,cand['columns']]=cand['candidate_columns'];assert state_hash(core)==cap['B_rest_sha'] and data_sha256(D)==ev['seal']['direct_sha']==prior['D_sha'];set_projector(core,D);dpin=state_hash(core);rp=rng_pin();clock=clocks(core);assert dpin==prior['D_rest_sha'] and rp==prior['D_rng_sha'] and list(clock)==prior['D_clock'];c=torch.load(a.prior/'robust.candidate_local.pt',weights_only=False,map_location='cpu');assert c['D_sha']==data_sha256(D) and c['seal']==prior['seal'];cols=c['columns'];C=D.clone();C[:,cols]=c['candidate_columns'];assert data_sha256(C)==prior['seal']['candidate_sha'];budget=min(norm(A,B),float(cap['stock_update_norm']));inc=budget-norm(A,D);assert (budget,inc)==(prior['stock_cap'],prior['increment_cap']) and norm(A,C)==prior['seal']['total_A_norm']<=budget and norm(D,C)==prior['seal']['increment']<=inc;del pair,cand,c;gc.collect()
  evidence=prior['evidence'];X=np.stack([unpack(z['x']).reshape(-1) for z in evidence]);y=np.array([z['target'] for z in evidence],dtype='i8');fids={v['id']:v for v in fits};assert len(evidence)==24 and sum(z['corrective_eos_teacher'] for z in evidence)==2
  for z in evidence:assert z['case_id'] in fids and z['source_pin']==next(p.qualified.packet.source_pin for k,p in zip(chart.names,chart.pins,strict=True) if k==fids[z['case_id']]['source'])
  score=native_scores(C,X);mar=panel_margins(C,X,y);assert min(mar)>=.02 and mar==prior['rounds'][prior['selected']]['post_margins'];x.update(D_sha=data_sha256(D),D_rest_sha=dpin,D_rng_sha=rp,D_clock=clock,stock_cap=budget,increment_cap=inc,robust_FIT_margin=min(mar),robust_FIT_score_shas=[data_sha256(r) for r in score],FIT_evidence_count=len(evidence))
  X0=np.stack([unpack(z['x']).reshape(-1) for z in evidence if z['duration']==0]);S0,s0=orientation(A,D,C,X0,cols,seed,budget,inc);assert s0['admitted'] and s0['candidate_sha']==prior['controls']['duration0_null']['candidate_sha'];x['duration0_control']=s0
  S,attempts=search(A,D,C,X,cols,seed,budget,inc);x['attempts']=attempts;assert attempts[0]['candidate_sha']==prior['controls']['all_span_null']['candidate_sha'] and attempts[0]['raw_max_drift']==prior['controls']['all_span_null']['old_fit_logits']['max_logit_drift'] and not attempts[0]['admitted'];save();print('search',[(r['offset'],r['raw_max_drift'],r['admitted']) for r in attempts],flush=True)
  if S is None:x.update(status='complete',held_refused='no_eligible_control',physical_ticks=0);save();return
  chosen=attempts[-1];assert chosen['admitted'];x['control_seal']=dict(fit_only=True,held_candidates_not_tuned=True,offset=chosen['offset'],candidate_sha=data_sha256(S),original_robust_unchanged=data_sha256(C));save()
  # At this boundary all precision/control criteria are verified. No prior held observations.
  x['held']={};reference={}
  for arm,W in [('baseline',D),('duration0_null',S0),('repaired_all_span_null',S),('robust',C)]:
   set_projector(core,W);pin=state_hash(core);docs=[]
   for n in DURS:
    for case in held:
     log=[];tl=[];ticks=[]
     with observed_ticks(core,ticks):
      with route(core,lex,chart,m,'source_chart',tl):
       with carrier(core,n,log):r=read(core,[case])
     assert state_hash(core)==pin and rng_pin()==rp and clocks(core)==clock and len(ticks)==r['report']['physical_ticks'] and log[0]['physical_ticks']==n
     neutral=tl[:-1];actual=tl[-1];assert len(neutral)==n//8 and all(t['prompt']==PROMPT and t['status']=='refused_source_multiplicity' for t in neutral) and actual['status']=='source_chart' and actual['source']==case['source'] and actual['map_sha']==chart.map_sha and actual['source_pin']==next(p.qualified.packet.source_pin for k,p in zip(chart.names,chart.pins,strict=True) if k==case['source'])
     # Same duration carrier dose + initial native prep input/event state, before answer token selection.
     first_key=(n,case['id']);first=dict(carrier=ticks[:n],preparation=ticks[n:n+2],stock_pole=actual['stock_pole']['sha'],mixed_pole=actual['mixed']['sha'],first_x=r['rows'][0]['x']['sha'])
     if arm=='baseline':reference[first_key]=first
     comp=reference[first_key];same=dict(carrier=first['carrier']==comp['carrier'],preparation=first['preparation']==comp['preparation'],stock_context=first['stock_pole']==comp['stock_pole'],mixed_context=first['mixed_pole']==comp['mixed_pole'],first_x=first['first_x']==comp['first_x']);assert all(same.values())
     docs.append(dict(duration=n,case=case,read=r,transport=[actual],neutral_transport=neutral,carrier=log,observed_ticks=ticks,matched_initial=same,margins=raw_margins(r,core,case)));print(arm,n,case['id'],r['report']['rows'][0]['observed_output'],r['report']['completed_correct'],flush=True)
   x['held'][arm]=dict(projector_sha=data_sha256(W),rows=docs);save()
  set_projector(core,B);assert state_hash(core)==cap['B_rest_sha'];x['status']='complete';save()
 finally:core.close()
if __name__=='__main__':main()
