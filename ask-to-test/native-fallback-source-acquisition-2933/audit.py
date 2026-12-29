"""Independent actual receipt audit; report source exposure, learning, aliases and lineages separately."""
import sys,json,gzip,math
from pathlib import Path
from collections import defaultdict,Counter
from statistics import median
import numpy as np
w=Path(sys.argv[1]);arms=('stock','primary3','full','sham')
def load(p):
 with (gzip.open(p,'rt')if p.suffix=='.gz'else p.open())as f:return list(map(json.loads,f))
def cosine(a,b):
 x=np.array(a['values'],dtype=float);y=np.array(b['values'],dtype=float)
 return float(x@y/(np.linalg.norm(x)*np.linalg.norm(y)))
def panel(rows):
 out={}
 for r in rows:
  assert r['row']['full_rank'] and r['scores'][0]['pos']==0
  z=r['scores'][0];prep=[p for p in r['events']if p['kind']=='prepare'];assert len(prep)==1
  clean=[p for p in r['events']if p['kind']=='cleanup']
  apical=[p for p in r['events']if p['kind']=='apical']
  out[r['case']]={'exact':r['row']['exact_eos'],'learned_eos':r['row']['learned_eos'],'winner':z['winner'],'eventful':z['eventful'],'decision_ids':r['row']['decision_ids'],'first_margin':r['row']['full_rank'][0]['margin'],'feature':z['feature'],'score_sha':z['score_sha'],'actual_q':z['query'],'presented_sha':z['presented']['sha'],'raw_preparation_query':prep[0]['raw'],'chosen':prep[0]['chosen'],'selected':prep[0]['selected_indices'],'cleanup':clean,'apical':apical,'sham':r['sham'],'ticks':r['row']['physical_ticks'],'owner':r['owner']}
 return out
def feature_pairs(by):
 pairs=[]
 for v in range(3):
  for j in (0,2):
   x=by[f'{j}-{v}'];y=by[f'{j+1}-{v}'];a=x['cleanup'];b=y['cleanup']
   fa=[p for p in a if p['path']=='fallback'];fb=[p for p in b if p['path']=='fallback']
   sameq=x['actual_q']['sha']==y['actual_q']['sha'];samefeat=x['feature']['sha']==y['feature']['sha']
   pairs.append({'pair':[f'{j}-{v}',f'{j+1}-{v}'],'short':j==0,'heldout':v==2,'both_fallback':len(fa)==len(fb)==1,'fallback_source_equal':fa[0]['source_ids']==fb[0]['source_ids']if len(fa)==len(fb)==1 else None,'fallback_q_cosine':cosine(fa[0]['q'],fb[0]['q'])if len(fa)==len(fb)==1 else None,'fallback_sdr_equal':fa[0]['SDR_sha']==fb[0]['SDR_sha']if len(fa)==len(fb)==1 else None,'same_cleanup_source_chain':[(t['path'],t['source_ids'])for t in a]==[(t['path'],t['source_ids'])for t in b],'same_cleanup_raw_query_chain':[t['q']['sha']for t in a]==[t['q']['sha']for t in b],'same_cleanup_sdr_chain':[t['SDR_sha']for t in a]==[t['SDR_sha']for t in b],'same_selected_rows':x['selected']==y['selected'],'selected_rows':[x['selected'],y['selected']],'same_prepared_q':x['chosen']['sha']==y['chosen']['sha'],'same_actual_q':sameq,'actual_q_cosine':cosine(x['actual_q'],y['actual_q']),'same_presented':x['presented_sha']==y['presented_sha'],'same_feature':samefeat,'same_scores':x['score_sha']==y['score_sha'],'both_eventful':x['eventful']and y['eventful'],'winners':[x['winner'],y['winner']],'both_exact':x['exact']and y['exact']})
 return pairs
def agg(by,case,prior=None):
 out={}
 for group,ks in [('all',list(case)),('train',[k for k,v in case.items()if v['split']=='train']),('heldout',[k for k,v in case.items()if v['split']=='heldout']),('short',[k for k,v in case.items()if v['contrast']=='short']),('long',[k for k,v in case.items()if v['contrast']=='long'])]:
  out[group]={'n':len(ks),'exact_eos':sum(by[k]['exact']for k in ks),'eventful_first':sum(by[k]['eventful']for k in ks),'actual_learned_eos':sum(by[k]['learned_eos']for k in ks),'new_exact':sum(by[k]['exact']and not prior[k]['exact']for k in ks)if prior else None,'lost_exact':sum(not by[k]['exact']and prior[k]['exact']for k in ks)if prior else None}
 return out
result={'arms':{}};starts={};panels={};schedules={}
for arm in arms:
 p=w/f'{arm}.jsonl'
 if not p.exists():p=w/f'{arm}.jsonl.gz'
 r=load(p)
 if not r or r[-1].get('status')!='complete':
  result['arms'][arm]={'status':'incomplete','last_stage':r[-1].get('stage')if r else None,'receipt_count':len(r)};continue
 assert 'exit 0'in (w/f'{arm}.guard').read_text()
 start=r[0];starts[arm]=start;case={z['key']:z for z in start['cases']};assert len(case)==12 and start['seed']==2933
 assert start['runtime']=='87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71'
 pp=defaultdict(list)
 for z in r:
  if z['stage']=='free':pp[z['label']].append(z)
  if z['stage']=='restore':assert z['exact']
 by={k:panel(v)for k,v in pp.items()};panels[arm]=by
 assert all(len(v)==12 for v in by.values())
 assert set(by)==({'pristine','post','crossover_stock'}if arm=='full'else{'pristine','post'})
 for k,v in by.items():
  own=[x['owner']for x in v.values()];assert all(x==own[0]for x in own)
 pristine_owner=next(iter(by['pristine'].values()))['owner']
 assert all(pristine_owner[k]==start['owner'][k] for k in ('clock','W','bank'))
 train=[z for z in r if z['stage']=='train'];assert len(train)==3
 schedules[arm]=[z['schedule']for z in train]
 lineage=defaultdict(Counter);write_counter=Counter();q_errors=[];sham_call_count=0;prep_fallbacks=0;first_row_owner={};first_conflicting_merge={}
 for z in train:
  assert len(z['writes'])==len(z['preps'])==len(z['schedule'])==24
  if z['wave']==1:assert z['before']==pristine_owner
  else:assert z['before']==train[z['wave']-2]['after']
  for i,(k,q,pw)in enumerate(zip(z['schedule'],z['preps'],z['writes'])):
   assert case[k]['split']=='train' and len(pw['response_ids'])==1 and pw['response_ids'][0]==case[k]['target'] and q['prompt']==case[k]['prompt'] and pw['lesson']==i
   poles=[np.array(p['values'])for p in q['poles']]
   if len(poles)>1:x=sum(p/np.linalg.norm(p)for p in poles)
   else:x=np.array(q['chosen']['values'])
   x=x/np.linalg.norm(x);actual=np.array(pw['q']['values']);q_errors.append(float(np.max(np.abs(x-actual))))
   if pw['n_after']>pw['n_before']:assert pw['row']==pw['n_before'];write_counter['new']+=1
   else:assert pw['pre_cosines'] and max(pw['pre_cosines'])>=.985-1e-6 and int(np.argmax(pw['pre_cosines']))==pw['row'];write_counter['merge']+=1
   row=str(pw['row']);word=case[k]['color']
   if row not in first_row_owner:first_row_owner[row]=word
   elif word!=first_row_owner[row]and row not in first_conflicting_merge:
    first_conflicting_merge[row]={'wave':z['wave'],'lesson':i,'original':first_row_owner[row],'incoming':word,'actual_max_prewrite_cosine':max(pw['pre_cosines']),'new_row':pw['n_after']>pw['n_before']}
   lineage[row][word]+=1
   prep_fallbacks+=sum(e['path']=='fallback'for e in q['cleanup'])
   sham_call_count+=len(q['sham'])
   for s in q['sham']:assert s['eligible'] and len(s['primary'])==len(s['actual'])
  assert Counter(z['schedule'])==Counter({k:3 for k,v in case.items()if v['split']=='train'})
 assert max(q_errors)<1e-5
 assert next(iter(by['post'].values()))['owner']==train[-1]['after']==r[-1]['owner']
 if arm=='full':assert next(iter(by['crossover_stock'].values()))['owner']==r[-1]['owner']
 result['arms'][arm]={'status':'complete','pristine_owner':pristine_owner,'initial_owner_before_prompt_inventory':start['owner'],'free':sum(len(v)for v in by.values()),'eval_ticks':sum(x['ticks']for v in by.values()for x in v.values()),'train_ticks':sum(z['ticks']for z in train),'updates':sum(z['updates']for z in train),'write_counts':write_counter,'lineage':{k:dict(v)for k,v in lineage.items()},'mixed_rows':[k for k,v in lineage.items()if len(v)>1],'first_conflicting_merge':first_conflicting_merge,'trace_rows':train[-1]['bank_rows'],'max_actual_query_join_error':max(q_errors),'train_fallbacks':prep_fallbacks,'train_sham_calls':sham_call_count,'panel':{k:{'metrics':agg(v,case,by['pristine']if k!='pristine'else None),'pairs':feature_pairs(v),'cases':{x:{j:y[j]for j in ('exact','learned_eos','eventful','winner','first_margin','selected','decision_ids')}for x,y in v.items()}}for k,v in by.items()}}
 if arm=='full':
  result['arms'][arm]['crossover']={'same_owner':True,'full_fallback_calls':sum(q['path']=='fallback'for x in by['post'].values()for q in x['cleanup']),'stock_fallback_calls':sum(q['path']=='fallback'for x in by['crossover_stock'].values()for q in x['cleanup']),'same_feature':sum(by['post'][k]['feature']['sha']==by['crossover_stock'][k]['feature']['sha']for k in case),'same_scores':sum(by['post'][k]['score_sha']==by['crossover_stock'][k]['score_sha']for k in case),'same_selected':sum(by['post'][k]['selected']==by['crossover_stock'][k]['selected']for k in case),'same_decisions':sum(by['post'][k]['decision_ids']==by['crossover_stock'][k]['decision_ids']for k in case)}
if len(starts)==4:
 base=starts['stock'];assert all(x['owner']==base['owner'] and x['cases']==base['cases']and x['source_hash']==base['source_hash']for x in starts.values())
 assert all(x==schedules['stock']for x in schedules.values());assert all(result['arms'][a]['pristine_owner']==result['arms']['stock']['pristine_owner']for a in arms);result['shared_initial_and_schedule']=True
 root=panels['stock']['pristine'];ex={}
 for arm in arms[1:]:
  other=panels[arm]['pristine'];unchanged=[]
  for k,x in root.items():
   y=other[k]
   src=lambda z:[(q['path'],q['source_ids'])for q in z['cleanup']]
   if src(x)==src(y):
    unchanged.append(k);assert x['feature']['sha']==y['feature']['sha'] and x['score_sha']==y['score_sha']and x['decision_ids']==y['decision_ids'],(arm,k,'changed unchanged-source native path')
  ex[arm]=unchanged
 result['pristine_unchanged_source_parity']=ex
print(json.dumps(result,indent=2,allow_nan=False))
