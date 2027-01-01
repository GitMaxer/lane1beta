"""Post-seal observational feasibility on archived unmodified stock ticks.
Never chooses/tunes threshold or actual future schedule; 64 first ticks fixed.
"""
import argparse,json
from pathlib import Path
from experiments.knowledge_core_unification.yellow.y483.adapter import load,HELD
from experiments.knowledge_core_unification.yellow.y483.opportunity import Policy
from hashlib import sha256

def main():
 p=argparse.ArgumentParser();p.add_argument('--directory',type=Path,required=True);p.add_argument('--seal',type=Path,required=True);p.add_argument('--out',type=Path,default=Path('feasibility.json'));a=p.parse_args();raw=a.seal.read_bytes();seal=json.loads(raw);m=Policy(**seal['models']['threshold']);out=[]
 for seed in HELD:
  x=load(a.directory/f'{seed}.json');rows=x['rows'][:128];counts=[]
  for z in range(2):
   rr=[r for r in rows if r['column']==z];pred=[m.predict(r) for r in rr];slots=[r['tick'] for r,q in zip(rr,pred) if q['accepted']];qualified=[r['tick'] for r,q in zip(rr,pred) if q['accepted'] and r['event']];counts.append(dict(zone=z,selected=slots,qualified=qualified,false=len(slots)-len(qualified),stock_opportunities=sum(r['event'] for r in rr)))
  out.append(dict(owner=seed,zones=counts,max_equal_batches=min(len(c['qualified']) for c in counts),complete_1=all(len(c['qualified'])>=1 for c in counts),complete_2=all(len(c['qualified'])>=2 for c in counts),complete_3=all(len(c['qualified'])>=3 for c in counts)))
 a.out.write_text(json.dumps(dict(scope='observational first64 unmodified stock held ticks, not native treated efficacy',seal_sha=sha256(raw).hexdigest(),owners=out),indent=2));print([(z['owner'],[len(q['qualified']) for q in z['zones']],z['max_equal_batches']) for z in out]);print({f'complete_{k}':sum(z[f'complete_{k}'] for z in out) for k in (1,2,3)})
if __name__=='__main__':main()
