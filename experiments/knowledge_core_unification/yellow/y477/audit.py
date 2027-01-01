"""Read-only validation of Y477 actual sparse dual replay and sealed repair.
Held rows only audited after seal; no tuning or candidate mutation.
"""
import argparse,json,math
from pathlib import Path
from hashlib import sha256
import numpy as np
import torch
from ziwago.organism.trainer_handoff import data_sha256

def unpack(v):
 b=bytes.fromhex(v['data']);assert sha256(b).hexdigest()==v['sha'];return np.frombuffer(b,dtype=v['dtype']).copy().reshape(v['shape'])

def check_rows(doc,W):
 out=[]
 for r in doc['rows']:
  x=torch.from_numpy(unpack(r['x']));s=x@W;assert data_sha256(s)==r['scores_sha'];out.append(dict(id=r['id'],position=r['position'],eventful=r['event'],selected=r['selected'],raw_argmax=int(s.argmax()),score_sha=r['scores_sha']))
 return out

def norm(a,b):return math.sqrt(sum(float(((a[:,i:i+2048].double()-b[:,i:i+2048].double())**2).sum()) for i in range(0,a.shape[1],2048)))

def main():
 p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);x=json.loads(a.archive.read_text());out=dict(seed=x['seed'],status=x['status'],archive_sha=sha256(a.archive.read_bytes()).hexdigest(),replay=x['replay'],training=x['training']);bp=a.archive.with_suffix('.BC_local.pt')
 if bp.exists():
  m=torch.load(bp,weights_only=False,map_location='cpu');B,S=m['B'],m['Cstock'];assert data_sha256(B)==x['B_projector_sha']==m['B_sha'] and data_sha256(S)==x['C_stock_projector_sha']==m['Cstock_sha'];out.update(stock_cap=norm(B,S),historical_exact_score_receipts=check_rows(x['fit']['B_committed'],B),current_prior_exact_score_receipts=check_rows(x['fit']['C_prior'],B))
  cp=a.archive.with_suffix('.D_sparse_local.pt')
  if cp.exists() and x.get('seal'):
   m2=torch.load(cp,weights_only=False,map_location='cpu');D=B.clone();D[:,m2['columns']]=m2['candidate_columns'];assert data_sha256(D)==m2['candidate_sha']==x['seal']['candidate_sha'] and x['seal']['fit_only'] and x['seal']['held_candidates_not_tuned'];out.update(represented_norm=norm(B,D),changed_columns=m2['columns'])
   if 'margin_repair' in x['arms']:out['held_repair_exact_score_receipts']=check_rows(x['arms']['margin_repair'],D)
   chosen=next((i for i,r in enumerate(x['solves']) if r.get('candidate_sha')==x['seal']['candidate_sha']),None)
   if chosen is not None:
    fitdoc=x['fit'][f'C_repair{chosen}'];out['actual_recovered_FIT_score_receipts']=check_rows(fitdoc,D)
    hs=[];before=[];after=[]
    for r in x['fit']['B_committed']['rows']:
     v=torch.from_numpy(unpack(r['x']));sb=v@B;sd=v@D;target=r['selected'];ob=sb.clone();od=sd.clone();ob[target]=-torch.inf;od[target]=-torch.inf;before.append(float(sb[target]-ob.max()));after.append(float(sd[target]-od.max()));hs.append(float((sd-sb).abs().max()))
    out['historical_old_margin_B']=before;out['historical_old_margin_D']=after;out['historical_old_max_logit_drift']=max(hs)
   changed=[]
   for i in range(0,B.shape[1],2048):changed.extend((torch.nonzero((D[:,i:i+2048]!=B[:,i:i+2048]).any(0)).ravel()+i).tolist())
   assert set(changed)<=set(m2['columns']);out['actual_changed_columns']=changed;out['active_workset_columns']=m2['columns']
 out['solves']=[{k:v for k,v in s.items() if k in ('round','status','reason','norm','lower_norm','lower','sweeps','updates','audits','represented_norm','actual_norm','exact_cap','primal_violation','stationarity','complementarity','gap','columns','target_only_status','target_only_norm','actual_margins','observed_joint_margins','native_materialization')} for s in x['solves']]
 out['exact_historical_control']={k:v for k,v in x.get('exact_historical_control',{}).items() if k in ('status','reason','norm','lower_norm','lower','sweeps','updates','audits','represented_norm','exact_cap')}
 out['arms']={k:[dict(id=r['case_id'],correct=r['completed_correct'],natural_eos=r['learned_eos'],output=r['observed_output']) for r in v['report']['rows']] for k,v in x['arms'].items()}
 a.out.write_text(json.dumps(out,indent=2,allow_nan=False));print(json.dumps({k:v for k,v in out.items() if not k.endswith('receipts')},indent=2))
if __name__=='__main__':main()
