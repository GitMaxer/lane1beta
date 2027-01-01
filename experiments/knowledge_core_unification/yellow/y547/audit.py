"""Independent exact resynthesis of finite control search and native held rows."""
import argparse,json,gc
from pathlib import Path
from hashlib import sha256
import numpy as np,torch
from experiments.knowledge_core_unification.yellow.y434.calibration import state_hash,clocks,rng_pin
from experiments.knowledge_core_unification.yellow.y442.physio_cover import unpack
from experiments.knowledge_core_unification.yellow.y450.run import set_projector
from experiments.knowledge_core_unification.yellow.y467.audit import audit_read
from experiments.knowledge_core_unification.yellow.y470.audit import raw_margins
from ziwago.organism.trainer_handoff import data_sha256
from experiments.knowledge_core_unification.yellow.y459.capture import fixture,make_core
from experiments.knowledge_core_unification.yellow.y482.run import PROMPT
from experiments.knowledge_core_unification.yellow.y530.run import norm,panel_margins,DURS
from experiments.knowledge_core_unification.yellow.y547.search import orientation,search,OFFSETS,native_scores

def main():
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--owner',type=Path,required=True);p.add_argument('--prior',type=Path,required=True);p.add_argument('--input',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();seed=28163;raw=a.input.read_bytes();x=json.loads(raw);capfile=a.owner/f'capture_{seed}_chart.json';cap=json.loads(capfile.read_text());ev=json.loads((a.owner/f'eval_{seed}_chart.json').read_text());pr=(a.prior/'robust.json').read_bytes();prior=json.loads(pr);assert x['status']=='complete' and x['prior_raw_sha']==sha256(pr).hexdigest() and x['prior_seal']==prior['seal'] and x['offsets']==list(OFFSETS);w,m,sources,fits,held=fixture(seed);core,lex,chart=make_core(seed,a.assets,w,m);out=dict(seed=seed,raw_sha=sha256(raw).hexdigest(),physical_ticks=0,score_rows=0,held={})
 try:
  core.spiking_language_loop.ensure_tokens(list(range(50257)));core.configure_online_learning(enabled=False);snap=torch.load(capfile.with_suffix('.B_rest_local.pt'),weights_only=False,map_location='cpu');core.load_runtime_state(snap,remove_missing_attributes=True);del snap;gc.collect()
  pair=torch.load(capfile.with_suffix('.ABP_local.pt'),weights_only=False,map_location='cpu');A,B=pair['A'],pair['B'];cand=torch.load(a.owner/f'candidate_{seed}_local.pt',weights_only=False,map_location='cpu');D=A.clone();D[:,cand['columns']]=cand['candidate_columns'];assert state_hash(core)==cap['B_rest_sha'] and data_sha256(D)==ev['seal']['direct_sha']==prior['D_sha'];set_projector(core,D);pin=state_hash(core);rp=rng_pin();clock=clocks(core);assert x['D_rest_sha']==pin and x['D_rng_sha']==rp and x['D_clock']==list(clock);c=torch.load(a.prior/'robust.candidate_local.pt',weights_only=False,map_location='cpu');assert c['D_sha']==data_sha256(D) and c['seal']==prior['seal'];cols=c['columns'];C=D.clone();C[:,cols]=c['candidate_columns'];assert data_sha256(C)==prior['seal']['candidate_sha'];budget=min(norm(A,B),float(cap['stock_update_norm']));inc=budget-norm(A,D);assert (budget,inc)==(x['stock_cap'],x['increment_cap']);del pair,cand,c;gc.collect()
  evidence=prior['evidence'];X=np.stack([unpack(z['x']).reshape(-1) for z in evidence]);y=np.array([z['target'] for z in evidence],dtype='i8');assert x['robust_FIT_margin']==min(panel_margins(C,X,y)) and x['robust_FIT_score_shas']==[data_sha256(r) for r in native_scores(C,X)]
  X0=np.stack([unpack(z['x']).reshape(-1) for z in evidence if z['duration']==0]);S0,s0=orientation(A,D,C,X0,cols,seed,budget,inc);assert x['duration0_control']==s0
  S,attempts=search(A,D,C,X,cols,seed,budget,inc);assert attempts==x['attempts'];out['attempts']=attempts
  if S is None:assert x.get('held_refused')=='no_eligible_control' and not x.get('held');a.out.write_text(json.dumps(out,indent=2));return
  assert x['control_seal']['candidate_sha']==data_sha256(S) and x['control_seal']['original_robust_unchanged']==data_sha256(C) and x['control_seal']['fit_only'] and x['control_seal']['held_candidates_not_tuned'] and x['control_seal']['offset']==attempts[-1]['offset'];out['control_seal']=x['control_seal'];ref={}
  for arm,W in [('baseline',D),('duration0_null',S0),('repaired_all_span_null',S),('robust',C)]:
   set_projector(core,W);pin=state_hash(core);assert x['held'][arm]['projector_sha']==data_sha256(W);docs=[]
   for v,(n,case) in zip(x['held'][arm]['rows'],[(n,c) for n in DURS for c in held],strict=True):
    assert v['duration']==n and v['case']==case;z=audit_read(v['read'],pin);z.update(raw_margins(v['read'],core,case));assert all(z[k]==vv for k,vv in v['margins'].items());ticks=v['observed_ticks'];log=v['carrier'][0];assert len(ticks)==z['ticks'] and log['physical_ticks']==n and log['start']==list(clock) and log['end']==[p+n for p in clock]
    for i,t in enumerate(ticks):
     assert t['start']==[p+i for p in clock] and t['end']==[p+i+1 for p in clock] and t['frame']['tick']==clock[0]+i+1
     unpack(t['input']);f=t['frame'];s=unpack(f['spikes']);assert s.shape==(2,1,128) and np.isin(s,[0,1]).all();unpack(f['mesh']);unpack(f['source']);unpack(f['zone_state'])
    t=v['transport'][0];assert len(v['neutral_transport'])==n//8 and all(q['prompt']==PROMPT and q['status']=='refused_source_multiplicity' for q in v['neutral_transport']) and t['status']=='source_chart' and t['source']==case['source'] and t['map_sha']==chart.map_sha and t['source_pin']==next(p.qualified.packet.source_pin for k,p in zip(chart.names,chart.pins,strict=True) if k==case['source'])
    k=(n,case['id']);first=dict(carrier=ticks[:n],preparation=ticks[n:n+2],stock_pole=t['stock_pole']['sha'],mixed_pole=t['mixed']['sha'],first_x=v['read']['rows'][0]['x']['sha'])
    if arm=='baseline':ref[k]=first
    comp=ref[k];same=dict(carrier=first['carrier']==comp['carrier'],preparation=first['preparation']==comp['preparation'],stock_context=first['stock_pole']==comp['stock_pole'],mixed_context=first['mixed_pole']==comp['mixed_pole'],first_x=first['first_x']==comp['first_x']);assert all(same.values()) and same==v['matched_initial'];out['physical_ticks']+=z['ticks'];out['score_rows']+=len(v['read']['rows']);docs.append(dict(id=case['id'],phase=case['phase'],duration=n,**z,matched_initial=same))
   out['held'][arm]=docs
  a.out.write_text(json.dumps(out,indent=2,allow_nan=False))
 finally:core.close()
if __name__=='__main__':main()
