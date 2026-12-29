"""Summarize actual native raw receipts without emitting opaque data."""
import argparse,collections,hashlib,json,math,statistics
from pathlib import Path
from independent_run import CORPUS,MODES

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def result_kind(q,es):
 if q.get("byte_complete") or q.get("complete"):return "complete"
 expected=q.get("expected") or q.get("targets");out=q.get("decoder") if "decoder" in q else q.get("decisions",[])
 if expected is None:return "negative_content" if any(t!=es for t in out) else "negative_no_content"
 for i,(wanted,actual) in enumerate(zip(expected,out)):
  if wanted!=actual:
   if actual==es:return "early_EOS"
   if wanted==es:return "late_or_missing_EOS"
   return "wrong_non_EOS"
 if len(out)<len(expected):return "incomplete_no_EOS"
 return "other_wrong"

def panel(rows,es):
 groups={}
 for q in rows:
  name='|'.join((q.get('source_mode','native'),q.get('kind','lexical'),q.get('context_kind','control')))
  z=groups.setdefault(name,dict(n=0,complete=0,owner_match=0,negative_head=0,wrong=collections.Counter(),ticks=0,decision_count=0,correct_prefix_content_margin_by_pos=collections.defaultdict(list),correct_prefix_EOS_margin_by_pos=collections.defaultdict(list)))
  z['n']+=1;z['ticks']+=q['ticks'];z['owner_match']+=int(q.get('lease_owner')==q.get('expected_owner')) if 'expected_owner' in q else 0;z['complete']+=int(q.get('byte_complete') or q.get('complete') or False)
  z['wrong'][result_kind(q,es)]+=1
  ds=q.get('distributions',[]);expected=q.get('expected') or q.get('targets')
  z['decision_count']+=len(ds)
  if q.get('kind')=='negative':z['negative_head']+=int(any(e['head'] for d in ds for e in d['evidence']))
  for d in ds:
   pos=d['pos']
   if not expected or pos>=len(expected) or list(d['prefix'])!=list(expected[:pos]):continue
   if expected[pos]!=es and 'target_minus_eos' in d:z['correct_prefix_content_margin_by_pos'][pos].append(d['target_minus_eos'])
   elif expected[pos]==es and 'target_score' in d:z['correct_prefix_EOS_margin_by_pos'][pos].append(d['eos_score']-d['opposite_score'])
 for z in groups.values():
  for k in ('correct_prefix_content_margin_by_pos','correct_prefix_EOS_margin_by_pos'):
   z[k]={str(p):dict(n=len(v),mean=statistics.mean(v),minimum=min(v),maximum=max(v)) for p,v in z[k].items()}
 return groups

def summarize_file(p):
 d=json.loads(p.read_text());r=d['result'];t=r['training'];es=r['owners'][0]['targets'][-1]
 assert all(q['targets'][-1]==es for q in r['owners'])
 g=t['encoder_directions'];a=t['encoder_applied'];s=[x for x in t['native_learning'] if x['loss_status']=='scored']
 u=t['updates'];assert len(g)==len(a)==len(s)==len(u)==sum(x['sll'] for x in t['lessons'])
 phase=collections.defaultdict(lambda:dict(scored=0,actual_writes=0,path_norm=0.,W_updates=0))
 for x,y,z,w in zip(g,a,s,u):
  assert len({x['tick'],y['tick'],z['tick'],w['clock']})==1 and x['target']==z['target']==w['target']
  if not x['admitted']:assert y['actual_delta_norm']==0 and y['before_sha']==y['after_sha']
  key='EOS' if x['target']==es else ('onset' if x['onset'] else 'continuation')
  q=phase[key];q['scored']+=1;q['actual_writes']+=int(y['actual_delta_norm']>0);q['path_norm']+=y['actual_delta_norm'];q['W_updates']+=int(w['actual_update_norm']>0)
 assert r['pre_state']['owners_sha']==r['post_state']['owners_sha']
 receipts=[dict(target=x['target'],pos=z['pos'],tick=x['tick'],scale=x['scale'],admitted=x['admitted'],actual_delta_norm=y['actual_delta_norm'],matrix_before=y['before_sha'],matrix_after=y['after_sha'],W_actual_update_norm=w['actual_update_norm']) for x,y,z,w in zip(g,a,s,u)]
 query_compact=[]
 for st in ('before','after'):
  # Compact public evidence: fixed query ordinals, not selected by output.
  for q in r[st]:
   if q['i'] not in (0,1,3,4,6,8,9,10):continue
   query_compact.append(dict(stage=st,case=q['i'],kind=q['kind'],context_kind=q['context_kind'],mode=q['source_mode'],target=q['expected'],selected=q['decoder'],complete=q['byte_complete'],owner_expected=q['expected_owner'],owner=q['lease_owner'],classification=result_kind(q,es),ticks=q['ticks'],positions=[dict(pos=d['pos'],prefix=d['prefix'],fresh=d['fresh'],argmax=d['decision_argmax'],rank=d.get('rank'),target_minus_EOS=d.get('target_minus_eos'),full_logit_sha=d['full_logit_sha']) for d in q['distributions']]))
 return dict(seed=r['seed'],arm=r['mode'],qualified=r['qualified'],source_pin=d['source'],source_digest=d['runtime_source_sha256'],torch_version=d['torch_version'],elapsed_seconds=d['elapsed_seconds'],raw_sha256=sha(p),tokens=[x['alternative'] for x in r['base']['cases']],words=[x['word'] for x in r['base']['cases']],old_free_before=[q['complete'] for q in r['base']['free']],old_acquisition=[dict(source=q['source'],history=q['history'],expected=q['targets'],selected=q['decisions'],classification=result_kind(q,es),finish=q['finish'],fresh=[row['fresh'] for row in q['rows']],observed_argmax=[row['argmax'] for row in q['rows']],expected_ranks=[row['rank'] for row in q['rows']]) for q in r['base']['free']],old_free_after=[q['complete'] for q in r['controls']],actual_physical_ticks=r['physical_ticks'],training_ticks=r['training_ticks'],SLL=r['sll'],verified_owner_instances=r['verified_owners'],public_calls=r['public_calls'],teacher_calls=r['teacher_calls'],before_state=r['pre_state'],after_state=r['post_state'],anchor_drift=r['anchor_drift'],phase_credit=phase,budget=t['budget'],before=panel(r['before'],es),after=panel(r['after'],es),old_controls=panel(r['controls'],es)),dict(seed=r['seed'],arm=r['mode'],training=receipts,query_receipts=query_compact)

def main():
 a=argparse.ArgumentParser();a.add_argument('--raw',type=Path,required=True);a.add_argument('--out',type=Path,required=True);v=a.parse_args()
 summaries=[];evidence=[];fail=[]
 for p in sorted(v.raw.glob('fresh_*.json')):
  s,e=summarize_file(p);summaries.append(s);evidence.append(e)
 for p in sorted(v.raw.glob('failed_*.txt')):
  _,seed,mode=p.stem.split('_',2)
  if not any(s['seed']==int(seed) and s['arm']==mode for s in summaries):fail.append(dict(seed=int(seed),arm=mode,sha256=sha(p),exception=p.read_text().splitlines()[-1]))
 matched={}
 for seed in CORPUS:
  rows=[r for r in summaries if r['seed']==seed]
  matched[seed]=dict(arms=[r['arm'] for r in rows],same_initial_live_state=all(x['before_state']==rows[0]['before_state'] for x in rows) if rows else None)
  assert matched[seed]['same_initial_live_state'] is not False
 doc=dict(experiment='independent position gate CPU pilot',completed=len(summaries),planned=len(CORPUS)*len(MODES),failed_attempts=fail,pending=[dict(seed=s,arm=m) for s in CORPUS for m in MODES if not any(x['seed']==s and x['arm']==m for x in summaries) and not any(x['seed']==s and x['arm']==m for x in fail)],matched_seed_state=matched,physical_ticks=sum(x['actual_physical_ticks'] for x in summaries),SLL=sum(x['SLL'] for x in summaries),owner_instances=sum(x['verified_owner_instances'] for x in summaries),runs=summaries)
 (v.out/'summary.json').write_text(json.dumps(doc,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
 (v.out/'evidence_excerpt.json').write_text(json.dumps(evidence,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n')
 (v.out/'LOCAL_RECEIPTS_SHA256SUMS').write_text(''.join(f"{sha(p)}  {p.name}\n" for p in sorted(v.raw.glob('fresh_*.json'))))
 print(json.dumps({k:v for k,v in doc.items() if k!='runs'},indent=2))
if __name__=='__main__':main()
