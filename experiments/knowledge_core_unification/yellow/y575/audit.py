"""Independent actual full-vocabulary and prefix logic for Y575.
Raw owner read/generation and projector tensors local only."""
import json,sys,hashlib
from pathlib import Path
import numpy as np,torch
from experiments.knowledge_core_unification.yellow.y575.prefix import qualified
from experiments.knowledge_core_unification.yellow.y575.run import fixture,MARGIN
from experiments.knowledge_core_unification.yellow.y450.run import arr
from experiments.knowledge_core_unification.yellow.y466.capture import norm_delta,make_core
from ziwago.organism.trainer_handoff import data_sha256
def audit(path,assets):
 b=path.read_bytes();doc=json.loads(b);assert doc['seed'] in (28461,28463,28467) and doc['status']!='running'
 body,m,states,sources,fits,held=fixture(doc['seed'])
 # Tokenize with native exact GPT-2 assets; no native tick or new training.
 core,lex,chart=make_core(doc['seed'],assets,m,sources)
 targets={c['id']:tuple(core.encode_text(c['answer'])) for c in fits+held};eos=core.eos_token_id;core.close()
 assert all(len(v)==2 for v in targets.values()) and len({v[0] for v in targets.values()})==1
 weights=torch.load(path.with_suffix('.weights_local.pt'),weights_only=False,map_location='cpu')
 assert all(data_sha256(w)==k for k,w in weights.items())
 out=dict(seed=doc['seed'],raw_sha=hashlib.sha256(b).hexdigest(),status=doc['status'],scope='two-token lexical source chart, no HKB physical source delivery',training_ticks=sum(v['ticks'] for v in doc['training']),physical_ticks=sum(v['ticks'] for v in doc['training']),score_rows=0,speech_attempts=0,fit={},held={})
 def verify(r,pin):
  W=weights[pin];out['physical_ticks']+=r['report']['physical_ticks'];out['speech_attempts']+=len(r['report']['rows'])
  for z in r['rows']:
   sc=torch.from_numpy(arr(z['x'])).to(W)@W;assert data_sha256(sc)==z['scores_sha'] and int(sc.argmax())==z['winner'];out['score_rows']+=1
  cnt=dict(attempts=0,completed=0,old=0,new=0,actual_prefix_rows=0,excluded_rows=0,corrective_content=0,corrective_eos=0,earned_eos=0);margins=[]
  for line in r['report']['rows']:
   cid=line['case_id'];rr=[v for v in r['rows'] if v['id']==cid];q=qualified(rr,targets[cid],eos=eos)
   assert q['completed']==bool(line['completed_correct'] and line['learned_eos']);cnt['attempts']+=1;cnt['completed']+=int(q['completed']);cnt['old']+=int(q['completed'] and cid.startswith(sources[0]['id']));cnt['new']+=int(q['completed'] and cid.startswith(sources[1]['id']))
   cnt['actual_prefix_rows']+=len(q['observations']);cnt['excluded_rows']+=len(rr)-len(q['observations']);cnt['corrective_content']+=sum(v['corrective'] and not v['corrective_eos'] for v in q['observations']);cnt['corrective_eos']+=sum(v['corrective_eos'] for v in q['observations']);cnt['earned_eos']+=sum(v['earned_eos'] for v in q['observations'])
   for v in q['observations']:
    sc=torch.from_numpy(arr(v['x'])).to(W)@W;y=v['target'];own=float(sc[y]);sc[y]=-torch.inf;margins.append(own-float(sc.max()))
  cnt['min_actual_margin']=min(margins,default=None);return cnt
 for name,r in doc['fit'].items():out['fit'][name]=verify(r,doc['weights'][name])
 for name,r in doc.get('held',{}).items():out['held'][name]=verify(r['raw'],doc['weights']['held_'+name])
 if doc['status']=='complete':
  assert doc['fit_gate'] and doc['seal']['fit_only'] and doc['seal']['held_candidates_not_tuned'] and out['held']['C']['attempts']==4
  C=weights[doc['seal']['C_sha']];S=weights[doc['seal']['S_sha']];A=weights[doc['A_sha']]; B=weights[doc['B_sha']]
  cap=norm_delta(B,A);assert abs(cap-doc['stock_cap'])<1e-10 and norm_delta(C,A)<=cap+1e-8 and abs(norm_delta(C,A)-norm_delta(S,A))<=1e-6
  finalname=next(k for k in reversed(list(doc['fit'])) if k.startswith('candidate_'));assert out['fit'][finalname]['completed']==4 and out['fit'][finalname]['min_actual_margin']>=MARGIN
  minm=1e30
  for r in doc['observations']:
   sc=torch.from_numpy(arr(r['x'])).to(C)@C;y=r['target'];own=float(sc[y]);sc[y]=-torch.inf;minm=min(minm,own-float(sc.max()))
  assert minm>=MARGIN;out['preserved_actual_margin']=minm;out['final_native_margin']=out['fit'][finalname]['min_actual_margin'];out['norm']=norm_delta(C,A);out['cap']=cap;out['candidate_sha']=doc['seal']['C_sha'];out['sham_sha']=doc['seal']['S_sha']
  e=doc['extension'];assert e['old_code_exact'] and e['old_latent_exact'] and e['fixed_context_bytes_exact'] and e['same_actual_A_pole_mixed_bytes_exact']
 else:assert not out['held']
 return out
if __name__=='__main__':print(json.dumps(audit(Path(sys.argv[1]),Path(sys.argv[2])),indent=2))
