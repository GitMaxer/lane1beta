"""Independent actual fresh A-only prefix/vocab audit, compact counts and SHA."""
import argparse,json
from hashlib import sha256
from pathlib import Path
import torch
from experiments.knowledge_core_unification.yellow.y575.prefix import qualified
from experiments.knowledge_core_unification.yellow.y466.audit import _rows
from experiments.knowledge_core_unification.yellow.y466.capture import norm_delta
from experiments.knowledge_core_unification.yellow.y442.physio_cover import unpack
from ziwago.organism.trainer_handoff import data_sha256
from .gate import classify,incremental
COUNTS=('native_committed_ticks','speech_attempts','full_vocab_score_rows','actual_held')
def digest(x):return sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def audit(path):
 raw=path.read_bytes();x=json.loads(raw);p=torch.load(path.with_suffix('.weights_local.pt'),weights_only=False,map_location='cpu');W0,A=p['W0'],p['A'];assert data_sha256(W0)==x['W0_sha']==p['W0_sha'] and data_sha256(A)==x['A_sha']==p['A_sha'];target=tuple(x['target_ids']);assert len(target)==2;stock=norm_delta(A,W0);assert stock==x['stock_cap'];ticks=sum(v['ticks'] for v in x['training']);attempts=0;scores=[];events=set();out=dict(seed=x['seed'],status=x['status'],raw_sha=sha256(raw).hexdigest(),W0_sha=x['W0_sha'],A_sha=x['A_sha'],stock_cap=stock,rounds=[],held={},A_restored_exact=x.get('A_restored_exact',False),refused=x.get('refused'),incremental_success=False,actual_held=0)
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
 base=x['fit']['A'];out['A_original_fit']=read(base,A,'actual_A_FIT');cases=[dict(id=z['case_id']) for z in base['report']['rows']];g=classify(base['rows'],cases,target,base['report']['rows']);assert digest(g)==digest(x['baseline_gate']);out['baseline_gate']=g['mode'];out['protected_complete_count']=len(g['protected_ids']);out['held_planned']=2 if g['mode']=='baseline_noop' else 6
 if g['mode']=='baseline_noop':
  assert not x['rounds'] and x['status']=='baseline_noop' and x['noop_seal']['held_candidates_not_tuned'] and set(x['held'])=={'A'};out['held']['A']=read(x['held']['A'],A,'A_held_noop');out['actual_held']=2
 else:
  byround={}
  for rr in x['rounds']:
   r={k:v for k,v in rr.items() if k not in ('candidate_columns_bytes','read','cases','columns')};out['rounds'].append(r)
   if 'solver' in r and 'columns' in r['solver']:r['solver']=dict(r['solver']);r['solver']['column_count']=len(r['solver'].pop('columns'))
   if 'candidate_columns_bytes' not in rr:continue
   cols=list(rr['columns']);w=W0.clone()
   if cols:w[:,cols]=torch.from_numpy(unpack(rr['candidate_columns_bytes']).copy())
   assert data_sha256(w)==rr['candidate_sha'] and norm_delta(w,W0)<=stock+1e-8;byround[rr['round']]=w;r['column_count']=len(cols)
   if 'read' in rr:
    r['fit']=read(rr['read'],w,'candidate_'+str(rr['round']));all_protected=all(next(v['completed_correct'] and v['learned_eos'] for v in rr['read']['report']['rows'] if v['case_id']==k) for k in g['protected_ids']);r['protected_complete_preserved']=bool(all_protected)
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
    if k in x.get('held',{}):out['held'][k]=read(x['held'][k],W,k+'_held');out['actual_held']+=len(x['held'][k]['report']['rows'])
   inc=incremental(*(x['held'][k]['report']['rows'] for k in ('A','C','S')));assert inc==x['incremental'];out['incremental']=inc;out['incremental_success']=inc['incremental_success']
  else:assert not x.get('held')
 out.update(native_committed_ticks=ticks,speculative_ticks=0,speech_attempts=attempts,full_vocab_score_rows=len(scores),score_receipts_sha=digest(scores),B_observed=False,physical_carrier=False)
 return out

def compact(paths):
 owners=[audit(p) for p in paths];seeds=[28731,28733,28737];assert [o['seed'] for o in owners]==seeds[:len(owners)];agg={k:sum(r[k] for r in owners) for k in COUNTS};agg.update(planned_owners=3,completed_owner_runs=len(owners),strict_incremental_owners=sum(r['incremental_success'] for r in owners),strict_cohort_success=sum(r['incremental_success'] for r in owners)>=2 and len(owners)==3,baseline_noop=sum(r['baseline_gate']=='baseline_noop' for r in owners),admission_refused=sum(r['status'] in ('admission_refused','native_FIT_refused','norm_sham_refused','zero_norm_sham_refused') for r in owners),gate_planned_held=sum(r['held_planned'] for r in owners),held_refused=sum(r['held_planned']-r['actual_held'] for r in owners));return dict(scope='compact per-owner and aggregate actual counts+SHA only, fresh fixed owner denominator3',owners=owners,aggregate=agg)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('inputs',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);r=compact(a.inputs);a.out.write_text(json.dumps(r,indent=2,allow_nan=False))
