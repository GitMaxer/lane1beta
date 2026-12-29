"""Detached conditional content order from actual full-vocab native rank, no masks."""
import gzip,json
from pathlib import Path
p=Path(__file__).parent;out={}
for s in (2333,2339):
 n=list(map(json.loads,gzip.open(p/f'{s}-typed-results/{s}-typed-main.jsonl.gz','rt')))
 out[str(s)]={}
 for label in ('after_training','eos_feasible75'):
  rows=[z for z in n if z['stage']=='free'and z['label']==label and z['row']['split']=='heldout'];assert len(rows)==12 and all(z['row']['full_rank'][0]['eventful']and z['row']['full_rank'][0]['winner_is_eos']for z in rows)
  q=[{'case':z['case'],'actual_rank':z['row']['full_rank'][0]['rank'],'content_rank_if_only_EOS_removed':z['row']['full_rank'][0]['rank']-1,'actual_read_sha':z['row']['full_rank'][0]['feature_sha256']}for z in rows]
  out[str(s)][label]={'conditional_top_nonEOS':sum(z['content_rank_if_only_EOS_removed']==1 for z in q),'other_content_ahead':sum(z['content_rank_if_only_EOS_removed']>1 for z in q),'rows':q}
print(json.dumps(out,indent=2))
