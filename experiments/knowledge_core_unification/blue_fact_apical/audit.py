"""Audit actual shared cue-only relational geometry, no new fitting."""
import argparse,base64,gzip,hashlib,json,math,statistics
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
from audit_fresh import verify,req
def read(p):
 with (gzip.open(p,'rt')if p.suffix=='.gz'else p.open()) as f:return [json.loads(x)for x in f]
def one(path):
 r=read(path);s=r[0];t=r[-1];req(s['stage']=='start'and s['seed']==3137 and s['shared_source']=='85c3a62fb86fd8e985120e0de0a80045d339a35f','fixed seed/shared source')
 if t['stage']!='terminal' or t['status']!='COMPLETE':return dict(status=t.get('status','PARTIAL'),terminal=t if t['stage']=='terminal'else None,stages=Counter(x['stage']for x in r))
 anchor=next(x for x in r if x['stage']=='initial_anchor');cases={c['key']:c for c in s['cases']}
 req(len(cases)==54 and all(c['response'] is None or c['response'].encode() not in c['prompt'].encode() and c['response_ids'][0]not in c['prompt_ids'] for c in cases.values()),'no teacher answer in native BPE source')
 train=[x for x in r if x['stage']=='training'];writes=[x for x in r if x['stage']=='relation_ca3_write'];traces=[x for x in r if x['stage']=='relation_native_trace'];native=[x for x in r if x['stage']=='native_pair_credit'];wr=[x for x in r if x['stage']=='writer']
 req(len(train)==3 and len(writes)==len(traces)==len(native)==72 and len(wr)==144,'actual fixed A72 receipt inventory')
 req(all(len(x['lessons'])==len(set(x['lessons']))==24 and x['physical_ticks']==240 for x in train),'physical equal A72')
 keys={};contexts=defaultdict(set)
 for w,z,n in zip(writes,traces,native):
  req(w['source']==z['source'] and w['row']==z['row'] and w['context']==z['context'] and z['fact_status']=='QUALIFIED','actual context fact capture')
  req(z['actual_training_target_ids']==cases[w['source']]['response_ids']+[50256] and [x['target_token_id']for x in n['actual']]==z['actual_training_target_ids'],'actual native teacher payload')
  key=tuple(w['key']);req(w['row'] not in keys or keys[w['row']]==key,'cross-identity row collapse')
  keys[w['row']]=key;contexts[w['row']].add(w['context'])
 req(len(keys)==8 and len(set(keys.values()))==8,'stable cue-role identity rows')
 def token_pairs(events):
  tx=[x for x in events if x['stage']=='relation_token_transport'];rs=[x for x in events if x['stage']=='relation_token_result'];req(len(tx)==len(rs),'native transport/result inventory')
  for x,y in zip(tx,rs):
   req(x['source']==y['source'] and x['pos']==y['pos'] and x['prefix']==y['prefix'] and not x['target_input']and not y['target_input'] and x['actual_transmitted']==y['actual_presented'],'actual presented native input exact')
   verify(x);verify(y);b=base64.b64decode(y['score_f32_b64'],validate=True);v=np.frombuffer(b,dtype='<f4');req(len(v)==50257 and np.isfinite(v).all() and hashlib.sha256(b).hexdigest()==y['score_f32_sha256'] and v.argmax()==y['raw_winner'],'actual full score vector/winner')
  return tx,rs
 def cues(events):
  rotated=[x for x in events if x['stage']=='blue_apical_rotation'];cons=[x for x in events if x['stage']=='blue_apical_consumed']
  req(len(rotated)==len(cons),'native apical consumed inventory')
  for x,y in zip(rotated,cons):req(x['source']==y['source']and x['pos']==y['pos']==0 and x['returned_cue_sha']==y['actual_cue_sha']and not x['target_input']and not y['target_input'],'actual native apical consumption')
  return len(rotated)
 training_cues=cues(r)
 tx,rs=token_pairs(r);req(len(tx)==144,'native teacher token transport inventory')
 transport=Counter((x['applied'],x['angle'])for x in tx)
 panels=[x for x in r if x['stage']=='panel'];req(Counter(z['tag']for z in panels)=={'stock-initial':16,'final':40,'negative':6,'apical-mode-crossover':16},'all native free panels')
 data=defaultdict(dict)
 for z in panels:
  c=cases[z['key']];verify(z['events']);want=z['expected'];raw=z['actual'];first=z['ranks'][0]
  if want:req(z['exact']==(raw['decision_ids']==want and raw['learned_eos'] and raw['eventless_decisions']==0 and raw['observed_output'].strip()==c['response']),'native exact+real EOS')
  sel=[x for x in z['scoped']if x['stage']=='relation_selected'and x['authority']]
  tr=[x for x in z['scoped']if x['stage']=='relation_apical'and x['trace_status']=='unique']
  if z['tag']!='stock-initial':
   req(z['owner_after']==t['final_owner'],'same owner restored')
   token,phys=token_pairs(z['scoped']);cue_count=cues(z['scoped'])
   req(len(token)==len(z['ranks']) and len(phys)==len(z['ranks']),'actual native free token inventory')
   
   if z['tag']=='final' and z['split']=='held_inverse_combo':req(not tr,'no false unseen inverse trace')
   if z['tag']=='negative'and z['key']not in ('neg-conflicting-relation','neg-missing-relation'):req(not sel and not any(x['applied']for x in token),'invalid input refused')
   source=token[0];row=sel[0]['row']if sel else None
  else:source={};row=None;cue_count=0
  for rr,receipt in zip(z['ranks'],z['receipts']):
   b=base64.b64decode(rr['score_f32_b64'],validate=True);v=np.frombuffer(b,dtype='<f4');req(len(v)==50257 and np.isfinite(v).all() and hashlib.sha256(b).hexdigest()==rr['score_f32_sha256'],'native rank full score')
   if rr['eventful']:req(int(v.argmax())==rr['winner']==receipt['argmax'],'native true full winner')
  data[z['tag']][z['key']]=dict(split=c['split'],role=c['source_role'],exact=z['exact'],first_eventful=first['eventful'],first_correct=bool(want and first['eventful']and first['winner']==want[0]),winner=first['winner']if first['eventful']else None,learned_eos=raw['learned_eos'],row=row,unique_trace=bool(tr),apical_rotations=cue_count,read=first['feature_sha256'],score=first['score_f32_sha256'],input=source.get('actual_transmitted_sha'),ticks=raw['physical_ticks'])
 def stats(k):
  q=data[k];out={}
  for split in sorted(set(z['split']for z in q.values())):
   xs=[v for v in q.values()if v['split']==split]
   out[split]=dict(n=len(xs),exact=sum(x['exact']is True for x in xs),eventful=sum(x['first_eventful']for x in xs),first_correct=sum(x['first_correct']for x in xs),unique_trace=sum(x['unique_trace']for x in xs),native_rows=sum(x['row']is not None for x in xs),immediate_eos=sum(x['winner']==50256 for x in xs))
  return out
 pairs=[]
 for n in range(4):
  for role in ('giver','receiver'):
   a,b=(data['final'][f'held-{c}-{n}-{role}']for c in (0,1))
   req(a['row']==b['row'],'stable row across independently observed contexts')
   pairs.append(dict(cue=n,role=role,row=a['row'],both_exact=a['exact']and b['exact'],both_eventful=a['first_eventful']and b['first_eventful'],input_distinct=a['input']!=b['input'],read_distinct=a['read']!=b['read'],score_distinct=a['score']!=b['score'],same_winner=a['winner']==b['winner']))
 return dict(status=t['status'],anchor=anchor['sha256'],terminal=t,training_cues=training_cues,train_ticks=sum(x['physical_ticks']for x in train),scored=sum(x['scored']for x in train),free=len(panels),eval_ticks=sum(z['actual']['physical_ticks']for z in panels),source_rows=len(keys),rows_by_context={k:sorted(v)for k,v in contexts.items()},transport={str(k):v for k,v in transport.items()},panels={k:stats(k)for k in data},pairs=pairs,data=data)
def main():
 p=argparse.ArgumentParser();p.add_argument('directory',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 d={}
 for arm in ('shared_fact','apical_context','apical_sham','continuation_only'):
  paths=[a.directory/(arm+'.jsonl.gz'),a.directory/(arm+'.jsonl')]
  path=next((x for x in paths if x.exists()),None)
  if path:d[arm]=one(path)
 a.out.write_text(json.dumps(dict(initial_anchor_equal=len({x.get('anchor')for x in d.values()})==1 and all(x['status']=='COMPLETE'for x in d.values()),arms=d),indent=2,allow_nan=False))
 for k,v in d.items():print(k,v['status'],v.get('panels'),sum(x['both_exact']for x in v.get('pairs',[])))
if __name__=='__main__':main()
