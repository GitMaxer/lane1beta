"""Post-seal observational fixed first64 analysis, no fitting."""
import argparse,json
from pathlib import Path
from hashlib import sha256
from experiments.knowledge_core_unification.yellow.y508.availability_adapter import load,NEUTRAL
from experiments.knowledge_core_unification.yellow.y491.domain_model import Policy
from experiments.knowledge_core_unification.yellow.y508.availability_train import learned_panel,typed_accepted
p=argparse.ArgumentParser();p.add_argument('--directory',type=Path,required=True);p.add_argument('--seal',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();raw=a.seal.read_bytes();s=json.loads(raw);assert tuple(s['held_ids'])==NEUTRAL[9:];h=[load(a.directory/f'{seed}.json') for seed in NEUTRAL[9:]];out=[]
for mode,r in s['models']['union'].items():
 model=Policy(**r['model']);rows=[]
 for owner in h:
  idx=owner['episodes'][0]['rows'][:128];cnt=[dict(tp=0,fp=0,actual_stock=0,conditional_reach=0) for _ in range(2)]
  for q in idx:
   pre=dict(q['pre'],safe=bool(q['pre']['safe'] and q['pre']['pre_refr_any']));d=model.predict({'pre':pre});z=q['column']
   if not d['accepted']:continue
   cnt[z]['tp']+=int(q['union']);cnt[z]['fp']+=int(not q['union']);cnt[z]['actual_stock']+=int(q['stock_event']);cnt[z]['conditional_reach']+=int(q['reachable'] is True)
  rows.append(dict(owner=owner['owner'],zones=cnt,both2=min(c['tp'] for c in cnt)>=2,both3=min(c['tp'] for c in cnt)>=3))
 out.append(dict(mode=mode,owners=rows,tp=sum(c['tp'] for r in rows for c in r['zones']),fp=sum(c['fp'] for r in rows for c in r['zones']),both2=sum(r['both2'] for r in rows),both3=sum(r['both3'] for r in rows)));print(mode,out[-1]['tp'],out[-1]['fp'],out[-1]['both2'],out[-1]['both3'])
a.out.write_text(json.dumps(dict(scope='post-seal observational first64; no threshold tuning, actual future branch/tonic efficacy not proven',seal_sha=sha256(raw).hexdigest(),models=out),indent=2))
