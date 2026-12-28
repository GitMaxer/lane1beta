"""Audit qualified block-margin decomposition and baseline raw identity."""
import sys,json,collections
from pathlib import Path
root=Path(sys.argv[1]);out={}
for seed in (1883,1885):
 r=list(map(json.loads,open(root/f'seed{seed}-block-native.jsonl')))
 h=list(map(json.loads,open(root/f'seed{seed}-local-native.jsonl')))
 assert r[-1]['stage']=='summary' and r[-1]['status']=='complete' and 'exit 0'in(root/f'seed{seed}-block.guard').read_text()
 hi={(x['label'],x['case']):x['row']for x in h if x['stage']=='free'and x['arm']=='control'}
 raw=[x for x in r if x['stage']=='free'];assert len(raw)==96 and all(hi.get((v['label'],v['case']))==v['row']for v in raw)
 out[seed]={'raw_exact':len(raw),'endpoints':{}}
 for lab in ['after_B120','after_B240','after_B360']:
  z=[x for x in r if x['stage']=='block_cross'and x['label']==lab];assert len(z)==16
  oldlost=[x for x in z if x['status']=='qualified'and x['case'].startswith('A') and x['post_native']['rank']!=1]
  posnew=[x for x in z if x['status']=='qualified'and x['case'].startswith('B') and x['post_native']['rank']==1]
  out[seed]['endpoints'][lab]={'status_counts':dict(collections.Counter(x['status']for x in z)),'lost_A_onsets':len(oldlost),'old_A_hybrid_rank1':{k:sum(x['detached_hybrids'][k]['rank']==1 for x in oldlost)for k in ['grounded_bundle','projected','rate']},'B_correct_onsets':len(posnew),'rows':z}
print(json.dumps(out,indent=2,allow_nan=False))
