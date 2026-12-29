"""Post-hoc observed correct-prefix contrast for the two seed301 recovered cases."""
import argparse,hashlib,json
from pathlib import Path
from independent_run import MODES
from probe import PIN
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--raw',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 rows=[];prefix_ref={}
 for mode in MODES:
  p=a.raw/f'fresh_301_{mode}.json';d=json.loads(p.read_text());assert d['source']==PIN
  r=d['result']
  for i,pos in ((2,0),(4,2)):
   q=next(x for x in r['after'] if x['source_mode']=='factor' and x['i']==i)
   x=next(x for x in q['distributions'] if x['pos']==pos and x['prefix']==q['expected'][:pos]);assert x['fresh']
   z=(tuple(x['prefix']),x['target'],tuple(q['expected']))
   assert i not in prefix_ref or z==prefix_ref[i];prefix_ref[i]=z
   rows.append(dict(mode=mode,case=i,source=q['source'],target=int(x['target']),prefix=x['prefix'],actual_decision_argmax=x['decision_argmax'],rank=x['rank'],target_score=x['target_score'],EOS_score=x['eos_score'],target_minus_EOS=x['target_minus_eos'],complete=q['byte_complete'],eventful=True,vocab_size=x['vocab_size'],full_logit_sha=x['full_logit_sha'],input_sha=x['input'],raw_sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
 (a.out/'matched_margin_audit.json').write_text(json.dumps(dict(method='post-hoc selection of the two recovered factor-heldout cases; compare actual correct prefixes and full native vocabulary, not a heldout tuning rule',rows=rows),ensure_ascii=False,allow_nan=False,indent=2)+'\n')
 print('verified',len(rows),'actual eventful correct-prefix rows')
