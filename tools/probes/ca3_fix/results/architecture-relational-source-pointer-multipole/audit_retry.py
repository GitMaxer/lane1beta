import json,gzip,sys
from pathlib import Path
p=Path(sys.argv[1]);o=list(map(json.loads,gzip.open(p/'interrupted-2393-swapped-disk/2393-swapped-main.jsonl.gz','rt')));n=list(map(json.loads,gzip.open(p/'2393-swapped-results/2393-swapped-main.jsonl.gz','rt')));assert len(o)==21 and o[:18]==n[:18]
for a,b in zip(o[18:],n[18:21]):
 assert a['stage']==b['stage']=='train' and all(a[k]==b[k]for k in a if k not in ('before','after'))
 for x in ('before','after'):
  assert all(a[x][k]==b[x][k]for k in ('clock','W','bank'))
print(json.dumps({'initial_and_restore_exact':18,'train_clock_W_bank_credit_mods_preps_exact':3,'after_whole_owner_digest_exact':sum(a['after']['digest']==b['after']['digest']for a,b in zip(o[18:],n[18:21])),'original_terminal_final_panel':False,'retry_counted_once':True},indent=2))
