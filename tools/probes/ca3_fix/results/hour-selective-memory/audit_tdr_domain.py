"""Detached current-state TDR rank attribution, NOT physical alternative reads.
Use actual observed pool orders; filter old active registry only for attribution.
At tiny full-domain panels, all actual candidates fit, so no unseen top-k support.
Does not alter native reports, train, or infer missing old states."""
import json,sys,collections,statistics
from pathlib import Path
root=Path(sys.argv[1])
def load(path):return [json.loads(l)for l in path.read_text().splitlines()]
out={}
for tag in sys.argv[2:]:
 cr=load(root/(tag+'-credit.jsonl'))
 b=[x for x in cr if x['stage']=='dend_basis']
 if not b:continue
 old=set(b[0]['old_vocab'])
 rec=[]
 for x in cr:
  if x['stage']!='tdr_support' or not x['qualified'] or not x['case'] or not x['case'][1].startswith('A-') or x['positions']!=0 or not x['case'][0].startswith('after_B'):continue
  # Stock reconstruction exact, actual candidate order for all three pools.
  scores={int(k):v for k,v in x['stock'].items()};full={};restricted={}
  for pool in ('pool_c','pool_a','pool_b'):
   tokens=x[pool]
   for i,k in enumerate(tokens):full[k]=full.get(k,0)+1/(i+1.)
   for i,k in enumerate(k for k in tokens if k in old):restricted[k]=restricted.get(k,0)+1/(i+1.)
  assert full==scores
  delta={k:full.get(k,0)-restricted.get(k,0)for k in old}
  rec.append({'arm':x['arm'],'label':x['case'][0],'case':x['case'][1],'old_rank_score_changes':delta,'old_max_abs':max(abs(v)for v in delta.values()),'new_tokens':sorted(set(scores)-old),'new_rank_score_sum':sum(v for k,v in scores.items() if k not in old),'actual_stock':scores,'current_state_old_only':restricted,'pool_b_order':x['pool_b'],'cos':x['cos']})
 out[tag]={'rows':rec,'groups':{}}
 for arm,label in sorted({(x['arm'],x['label'])for x in rec}):
  v=[x for x in rec if x['arm']==arm and x['label']==label]
  out[tag]['groups'][arm+'/'+label]={'n':len(v),'n_old_score_shift':sum(x['old_max_abs']>0 for x in v),'avg_old_max_abs':statistics.mean(x['old_max_abs']for x in v),'avg_new_rank_mass':statistics.mean(x['new_rank_score_sum']for x in v)}
print(json.dumps(out,indent=2))
