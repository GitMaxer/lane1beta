"""Independent actual A-only score/prefix/margin audit; compact metrics only."""
import argparse,json,collections
from hashlib import sha256
from pathlib import Path
import numpy as np
import torch
from experiments.knowledge_core_unification.yellow.y575.prefix import qualified
from experiments.knowledge_core_unification.yellow.y466.audit import _rows
from experiments.knowledge_core_unification.yellow.y466.capture import norm_delta
from experiments.knowledge_core_unification.yellow.y442.physio_cover import unpack
from ziwago.organism.trainer_handoff import data_sha256

def digest(x):return sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def audit(path,prior_path):
 raw=path.read_bytes();x=json.loads(raw);old=json.loads(prior_path.read_bytes());p=torch.load(path.with_suffix('.weights_local.pt'),weights_only=False,map_location='cpu');W0,A=p['W0'],p['A'];assert data_sha256(W0)==x['W0_sha']==p['W0_sha'] and data_sha256(A)==x['A_sha']==p['A_sha'];assert [(z['id'],z['position'],z['x']['sha'],z['scores_sha']) for z in x['fit']['A']['rows']]==[(z['id'],z['position'],z['x']['sha'],z['scores_sha']) for z in old['A_original_baseline']['rows']];assert tuple(x['target_ids'])==tuple(old['target_token_ids'][0]);target=tuple(x['target_ids']);stock=norm_delta(A,W0);assert stock==x['stock_cap'];ticks=sum(v['ticks'] for v in x['training']);attempts=0;scores=[];events=set();out=dict(seed=x['seed'],status=x['status'],raw_sha=sha256(raw).hexdigest(),prior_sha=sha256(prior_path.read_bytes()).hexdigest(),W0_sha=x['W0_sha'],A_sha=x['A_sha'],A_original_score_parity=True,stock_cap=stock,rounds=[],held={},A_restored_exact=x.get('A_restored_exact',False),refused=x.get('refused'))
 def read(r,W,label):
  nonlocal ticks,attempts
  _rows(r);ticks+=r['report']['physical_ticks'];attempts+=len(r['report']['rows']);rr=[]
  for z in r['rows']:
   score=torch.from_numpy(unpack(z['x']).copy())@W;assert data_sha256(score)==z['scores_sha'] and int(score.argmax())==z['winner'];scores.append((label,z['id'],z['position'],z['scores_sha']))
  for z in r['report']['rows']:
   q=qualified([v for v in r['rows'] if v['id']==z['case_id']],target);dec=tuple(z['decision_ids']);rr.append(dict(complete=bool(z['completed_correct'] and q['completed']),first=len(dec)>0 and dec[0]==target[0],suffix=len(dec)>1 and dec[:2]==target,natural_eos=bool(z['learned_eos']),prefix=q['observed_prefix']))
   if label=='actual_A_FIT' or label.startswith('candidate_'):
    for e in q['observations']:events.add((label,e['id'],e['position'],e['x']['sha'],e['target'],e['scores_sha'],e['actual_selected'],tuple(e['actual_prefix'])))
  return dict(attempts=len(rr),complete=sum(v['complete'] for v in rr),shared_first=sum(v['first'] for v in rr),intended_suffix=sum(v['suffix'] for v in rr),natural_eos=sum(v['natural_eos'] for v in rr))
 out['A_original_fit']=read(x['fit']['A'],A,'actual_A_FIT');assert out['A_original_fit']['complete']==1;C=None;byround={}
 for rr in x['rounds']:
  r={k:v for k,v in rr.items() if k not in ('candidate_columns_bytes','read','cases','columns')};out['rounds'].append(r)
  if 'solver' in r and 'columns' in r['solver']:r['solver']=dict(r['solver']);r['solver']['column_count']=len(r['solver'].pop('columns'))
  if 'candidate_columns_bytes' not in rr:continue
  cols=list(rr['columns']);w=W0.clone()
  if cols:w[:,cols]=torch.from_numpy(unpack(rr['candidate_columns_bytes']).copy())
  assert data_sha256(w)==rr['candidate_sha'] and norm_delta(w,W0)<=stock+1e-8;byround[rr['round']]=w;r['column_count']=len(cols)
  if 'read' in rr:r['fit']=read(rr['read'],w,'candidate_'+str(rr['round']))
 observed=x.get('observations',[])
 for e in observed:assert (e['scope'],e['id'],e['position'],e['x']['sha'],e['target'],e['scores_sha'],e['actual_selected'],tuple(e['actual_prefix'])) in events
 out.update(actual_evidence_count=len(observed),evidence_sha=digest(observed),corrective_suffix_count=sum(e['corrective'] and e['position']==1 for e in observed),corrective_eos_count=sum(e['corrective_eos'] for e in observed),earned_eos_count=sum(e['earned_eos'] for e in observed))
 if 'seal' in x:
  s=x['seal'];C=byround[s['round']];loc=torch.load(path.with_suffix('.candidate_local.pt'),weights_only=False,map_location='cpu');S=W0.clone();S[:,loc['columns']]=loc['S'];assert data_sha256(C)==s['C_sha'] and data_sha256(S)==s['S_sha'];assert s['held_candidates_not_tuned'] and norm_delta(S,W0)<=stock+1e-8 and abs(norm_delta(S,W0)-norm_delta(C,W0))<=1e-6
  mm=[]
  for e in observed:
   score=torch.from_numpy(unpack(e['x']).copy())@C;y=e['target'];own=float(score[y]);score[y]=-torch.inf;mm.append(own-float(score.max()))
  assert min(mm)>=.02;out['seal']={k:v for k,v in s.items() if k!='columns'};out['seal']['column_count']=len(s['columns']);out['seal']['independent_per_row_min_margin']=min(mm)
  if x.get('sham_fit') is not None:out['sham_fit']=read(x['sham_fit'],S,'S_fit')
  for k,W in [('A',A),('C',C),('S',S)]:
   if k in x.get('held',{}):out['held'][k]=read(x['held'][k],W,k+'_held')
 out.update(native_committed_ticks=ticks,speculative_ticks=0,speech_attempts=attempts,full_vocab_score_rows=len(scores),score_receipts_sha=digest(scores),B_observed=False,physical_carrier=False)
 return out
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,required=True);p.add_argument('--prior',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);r=audit(a.archive,a.prior);a.out.write_text(json.dumps(r,indent=2,allow_nan=False))
