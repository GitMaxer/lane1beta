"""Recompute full-vocab lexical retention from actual committed IDs/rank receipts."""
import collections,gzip,json,statistics,hashlib
from pathlib import Path
root=Path(__file__).parent
def read(p):
 with gzip.open(p,'rt') as f:return {x['stage']:x for x in map(json.loads,f)}
out={'source_sha':'a1666d01d7dfccb0d9ec6ebb15177b300e8a4844','seeds':{}}
for p in sorted(root.glob('full-seed*.jsonl.gz')):
 d=read(p);st=d['start'];s=d.get('summary',{});rec={'status':s.get('status','incomplete'),'vocab':st['actual_vocab'],'stages':{},'summary':s}
 for stage in ('after_A','after_native_B','post_B_old_A_W_diagnostic','post_B_old_EOS_only','post_B_post_EOS_old_other'):
  if stage not in d:continue
  rows=d[stage]['rows'];groups={}
  for fam in ('A','B'):
   rr=[r for r in rows if r['family']==fam]
   if not rr:continue
   n=collections.Counter();ranks=[];margins=[]
   for r in rr:
    picked=r['decision_ids'];exact=picked==[r['target'],50256] and r['learned_eos'] and not r['eventless_decisions'];assert exact==r['exact_eos']
    n.update({'n':1,'exact':int(exact),'first':int(r['first_correct']),'premature_eos':int(picked==[50256]),'learned_eos':int(r['learned_eos']),'eventless':int(bool(r['eventless_decisions']))})
    if r['full_rank'] and r['full_rank'][0].get('rank') is not None:ranks.append(r['full_rank'][0]['rank']);margins.append(r['full_rank'][0]['margin'])
   groups[fam]={'counts':dict(n),'median_first_rank':statistics.median(ranks) if ranks else None,'median_first_margin':statistics.median(margins) if margins else None}
  rec['stages'][stage]=groups
 if 'native_B_train' in d:
  b=d['native_B_train'];rec['training']={'physical_ticks':b['physical_ticks'],'receipt':{k:v for k,v in b['training_receipt'].items() if k!='pair_training_statuses'},'state_changed':{k:v!=b['after'][k] for k,v in b['before'].items()}}
 if 'column_deltas' in d:rec['column_deltas']=d['column_deltas']
 out['seeds'][p.name]=rec
out['receipt_sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in root.glob('*.jsonl.gz')}
(root/'summary.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps({k:{'status':v['status'],'stages':v['stages']} for k,v in out['seeds'].items()},indent=2))
