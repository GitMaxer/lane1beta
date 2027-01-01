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
from experiments.knowledge_core_unification.yellow.y485.online import digest
def audit(path,assets):
 b=path.read_bytes();doc=json.loads(b);assert doc['seed'] in (28461,28463,28467) and doc['status']!='running'
 training=sum(v['ticks'] for v in doc['training']);ledger=doc['read_ledger']
 assert doc['physical_ticks']==training+sum(v['ticks'] for v in ledger) and doc['speech_attempts']==sum(v['actual_attempts'] for v in ledger)
 out=dict(seed=doc['seed'],raw_sha=hashlib.sha256(b).hexdigest(),status=doc['status'],scope='two-token lexical source chart, no HKB physical source delivery',training_ticks=training,physical_ticks=doc['physical_ticks'],speech_attempts=doc['speech_attempts'],score_rows=0,verified_report_ticks=training,verified_speech_attempts=0,fit={},held={},partial_read_attempts=[dict(v) for v in ledger if not v['report_complete']],error=doc.get('error'))
 if not doc['fit'] and not doc.get('held'):
  out.update(unreported_ticks=out['physical_ticks']-training,unreported_attempts=out['speech_attempts'],audit_authority='no_report_engineering_refusal');return out
 body,m,states,sources,fits,held=fixture(doc['seed'])
 # Native exact GPT-2 assets; no native tick or new training.
 core,lex,chart=make_core(doc['seed'],assets,m,sources)
 targets={c['id']:tuple(core.encode_text(c['answer'])) for c in fits+held};phase={c['id']:c['phase'] for c in fits+held};eos=core.eos_token_id;core.close();del core,lex,chart
 assert all(len(v)==2 for v in targets.values()) and len({v[0] for v in targets.values()})==1
 weights=torch.load(path.with_suffix('.weights_local.pt'),weights_only=False,map_location='cpu')
 assert all(data_sha256(w)==k and w.shape[1]==50257 for k,w in weights.items())
 by_name={v['name']:v for v in ledger};assert len(by_name)==len(ledger);fit_lineage={}
 def verify(name,r,pin):
  W=weights[pin];l=by_name[name];assert l['report_complete'] and l['ticks']==r['report']['physical_ticks'] and l['actual_attempts']==len(r['report']['rows'])==l['requested'] and r['rollback_exact'] and r['report']['registered_vocab_count']==50257
  out['verified_report_ticks']+=r['report']['physical_ticks'];out['verified_speech_attempts']+=len(r['report']['rows'])
  for z in r['rows']:
   sc=torch.from_numpy(arr(z['x'])).to(W)@W;assert data_sha256(sc)==z['scores_sha'] and int(sc.argmax())==z['winner'];out['score_rows']+=1
  cnt=dict(attempts=0,completed=0,old=0,new=0,actual_prefix_rows=0,excluded_rows=0,corrective_content=0,corrective_eos=0,earned_eos=0);margins=[]
  for line in r['report']['rows']:
   cid=line['case_id'];rr=[v for v in r['rows'] if v['id']==cid];q=qualified(rr,targets[cid],eos=eos)
   assert q['completed']==bool(line['completed_correct'] and line['learned_eos']);cnt['attempts']+=1;cnt['completed']+=int(q['completed']);cnt['old']+=int(q['completed'] and phase[cid]=='A');cnt['new']+=int(q['completed'] and phase[cid]=='B')
   cnt['actual_prefix_rows']+=len(q['observations']);cnt['excluded_rows']+=len(rr)-len(q['observations']);cnt['corrective_content']+=sum(v['corrective'] and not v['corrective_eos'] for v in q['observations']);cnt['corrective_eos']+=sum(v['corrective_eos'] for v in q['observations']);cnt['earned_eos']+=sum(v['earned_eos'] for v in q['observations'])
   for v in q['observations']:
    if name=='A_projector_B_rest' or name.startswith('candidate_'):
     fit_lineage.setdefault((v['id'],v['position'],v['x']['sha'],v['target']),v)
    sc=torch.from_numpy(arr(v['x'])).to(W)@W;y=v['target'];own=float(sc[y]);sc[y]=-torch.inf;margins.append(own-float(sc.max()))
  cnt['min_actual_margin']=min(margins,default=None);return cnt
 for name,r in doc['fit'].items():out['fit'][name]=verify(name,r,doc['weights'][name])
 for name,r in doc.get('held',{}).items():out['held'][name]=verify('held_'+name,r['raw'],doc['weights']['held_'+name])
 out['unreported_ticks']=out['physical_ticks']-out['verified_report_ticks'];out['unreported_attempts']=out['speech_attempts']-out['verified_speech_attempts'];assert out['unreported_ticks']>=0 and out['unreported_attempts']>=0
 if doc['status']!='failed':assert out['unreported_ticks']==out['unreported_attempts']==0
 if 'A_gate' in doc:
  assert len(doc['A_gate']['cases'])==out['fit']['A_before_append']['attempts']==2 and doc['A_gate']['qualified']==(out['fit']['A_before_append']['completed']==2)
 if doc['status']=='initial_A_two_token_fit_refusal':
  assert not doc['A_gate']['qualified'] and [v['phase'] for v in doc['training']]==['A'] and set(out['fit'])=={'A_before_append'} and not out['held'] and 'extension' not in doc
 if doc['status']=='old_at_B_prefix_refusal':assert len(doc['old_at_B']['cases'])==2 and not doc['old_at_B']['qualified'] and not out['held']
 if 'B_sha' in doc and doc['status']!='failed':assert doc['B_rest_rollback_exact']
 if doc['status']=='complete':
  assert doc['fit_gate'] and doc['seal']['fit_only'] and doc['seal']['held_candidates_not_tuned'] and out['held']['C']['attempts']==4
  C=weights[doc['seal']['C_sha']];S=weights[doc['seal']['S_sha']];A=weights[doc['A_sha']];B=weights[doc['B_sha']]
  cap=norm_delta(B,A);assert abs(cap-doc['stock_cap'])<1e-10 and norm_delta(C,A)<=cap+1e-8 and abs(norm_delta(C,A)-norm_delta(S,A))<=1e-6
  cm=torch.any(C!=A,dim=0);sm=torch.any(S!=A,dim=0);same=bool(torch.equal(cm,sm));out['represented_sham_mask']=dict(equal=same,candidate_columns=int(cm.sum()),sham_columns=int(sm.sum()))
  if not same:out['qualification_refused']='represented_sham_changed_column_mask_mismatch'
  finalname=next(k for k in reversed(list(doc['fit'])) if k.startswith('candidate_'));assert out['fit'][finalname]['completed']==4 and out['fit'][finalname]['min_actual_margin']>=MARGIN
  minm=1e30;keys=set()
  for r in doc['observations']:
   k=(r['id'],r['position'],r['x']['sha'],r['target']);assert k not in keys and k in fit_lineage and digest({a:v for a,v in r.items() if a!='native_margin'})==digest(fit_lineage[k]),'all solver rows have original actual FIT-only prefix lineage';keys.add(k)
   sc=torch.from_numpy(arr(r['x'])).to(C)@C;y=r['target'];own=float(sc[y]);sc[y]=-torch.inf;minm=min(minm,own-float(sc.max()))
  assert keys==set(fit_lineage),'all final actual FIT prefix rows retained';out['actual_fit_lineage_rows']=len(keys);out['actual_fit_lineage_sha']=digest([fit_lineage[k] for k in sorted(keys)])
  assert minm>=MARGIN and abs(minm-doc['preserved_margin'])<1e-7;out['preserved_actual_margin']=minm;out['final_native_margin']=out['fit'][finalname]['min_actual_margin'];out['norm']=norm_delta(C,A);out['cap']=cap;out['candidate_sha']=doc['seal']['C_sha'];out['sham_sha']=doc['seal']['S_sha']
  e=doc['extension'];assert e['old_code_exact'] and e['old_latent_exact'] and e['fixed_context_bytes_exact'] and e['same_actual_A_pole_mixed_bytes_exact']
 elif out['held']:assert doc['status']=='failed' and doc.get('seal',{}).get('fit_only'),'only prior-sealed partial engineering failure may contain held reads'
 return out
if __name__=='__main__':print(json.dumps(audit(Path(sys.argv[1]),Path(sys.argv[2])),indent=2))
