"""Post-seal archived proof only. No native preview/committed tick, exact work
saving prediction for fixed Y522 raw trajectory after Y526/Y509."""
import argparse,json
from pathlib import Path
from fractions import Fraction
from experiments.knowledge_core_unification.yellow.y526.lazy import lazy_select
from experiments.knowledge_core_unification.yellow.y509.budget import certify
def run(doc):
 res=[]
 for a in doc['attempts']:
  bp=a['plans']['fixed'];masses=[[z['mass'] for z in col] for col in bp['batches']]
  for mode,arm in a['arms'].items():
   cur=[0,0];spent=[0,1];kept=preview=skip=0;terminal=None
   for r in arm['records']:
    p=certify(masses,cur,spent,bp['budget'])
    if p['status']=='terminal_budget_refusal':terminal=p;break
    idx={tuple(c['subset']):c for c in r['candidates']};specs=[]
    for ss,c in idx.items():
     mass=sum((Fraction(*masses[z][cur[z]]) for z in ss),Fraction());specs.append(dict(subset=ss,mass=(mass.numerator,mass.denominator)))
    winner,proof=lazy_select(specs,lambda s:idx[s['subset']]);assert (winner['subset'] if winner else None)==r['selected'];preview+=len(proof['tested']);skip+=len(proof['skipped']);kept+=1;cur=r['receipt']['cursor'];spent=r['receipt']['spent']
   res.append(dict(source=a['source'],mode=mode,old_committed=arm['route_ticks'],new_committed=kept,old_preview=arm['preview_ticks'],new_preview=preview,skip=skip,terminal=terminal is not None))
 return res
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();d=run(json.loads(a.archive.read_bytes()));a.out.write_text(json.dumps(d,indent=2));print(json.dumps(d))
