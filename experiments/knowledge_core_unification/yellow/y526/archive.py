"""Archived full candidate panel: prove lazy exact choice equivalence under
same current state. Preview outcomes read only when evaluation requested by
lazy policy, then compared with original full selection. No new ticks."""
import argparse,json
from pathlib import Path
from hashlib import sha256
from fractions import Fraction as F
from experiments.knowledge_core_unification.yellow.y526.lazy import lazy_select,rational
from experiments.knowledge_core_unification.yellow.y509.budget import certify

def run(path):
 raw=path.read_bytes();doc=json.loads(raw);seed=doc['seed']
 if doc['status']!='complete':
  assert not doc['attempts'];return dict(seed=seed,status=doc['status'],raw_sha=sha256(raw).hexdigest(),arms=[])
 results=[]
 for a in doc['attempts']:
  plan=a['plans']['fixed'];masses=[[b['mass'] for b in z] for z in plan['batches']]
  for mode,arm in a['arms'].items():
   orig=lazy=0;rows=[];cursor=[0,0];spent=[0,1];terminal=None
   for i,r in enumerate(arm['records']):
    proof=certify(masses,cursor,spent,plan['budget'])
    if terminal is None and proof['status']=='terminal_budget_refusal':terminal=i
    cs=r['candidates'];specs=[];by={}
    for c in cs:
     sub=tuple(c['subset']);d=c['raw']['receipt']['decision'];assert sub==tuple(z for z,b in enumerate(d['batches']) if b is not None)
     mass=sum((rational(plan['batches'][z][d['batches'][z]]['mass']) for z in sub),F(0));specs.append(dict(subset=sub,mass=(mass.numerator,mass.denominator)));by[sub]=c
    best,receipt=lazy_select(specs,lambda s:by[s['subset']]);expected=tuple(r['selected']) if r['selected'] is not None else None
    if mode!='always_stock':assert (tuple(best['subset']) if best else None)==expected
    orig+=len(cs);lazy+=len(receipt['tested']);rows.append(dict(tick=r['receipt']['decision']['tick'],preview_original=len(cs),preview_lazy=len(receipt['tested']),skipped=receipt['skipped'],selected=expected))
    cursor=r['receipt']['cursor'];spent=r['receipt']['spent']
   terminal_saved=0;terminal_preview_saved=0
   if terminal is not None:
    assert arm['status']!='support_complete';terminal_saved=arm['physical_ticks']-terminal
    terminal_preview_saved=sum(len(r['candidates']) for r in arm['records'][terminal:])
   results.append(dict(source=a['source'],mode=mode,actual_status=arm['status'],field_status=arm['field']['status'],committed=arm['physical_ticks'],speculative_original=orig,speculative_lazy=lazy,speculative_avoidable=orig-lazy,terminal_earliest=terminal,terminal_committed_avoidable=terminal_saved,terminal_preview_avoidable=terminal_preview_saved,reported_preview_seconds=sum(r['preview_seconds'] for r in arm['records']),reported_actual_seconds=sum(r['actual_seconds'] for r in arm['records']),rows=rows))
 return dict(seed=seed,status=doc['status'],raw_sha=sha256(raw).hexdigest(),arms=results)
def main():
 p=argparse.ArgumentParser();p.add_argument('--directory',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seeds',type=int,nargs='+',default=[28221,28223,28227]);a=p.parse_args()
 owners=[run(a.directory/f'{seed}.json') for seed in a.seeds];arms=[r for o in owners for r in o['arms']]
 summary={k:sum(r[k] for r in arms) for k in ('committed','speculative_original','speculative_lazy','speculative_avoidable','terminal_committed_avoidable','terminal_preview_avoidable','reported_preview_seconds','reported_actual_seconds')};summary['all_attempts']=len(arms);summary['qualified_fields']=sum(r['field_status']=='qualified_support_assisted' for r in arms);summary['matched_preview_selections']=sum(r['committed'] for r in arms if r['mode']!='always_stock')
 a.out.write_text(json.dumps(dict(scope='archive math only, no physical savings or wall-clock claim; terminal and lazy savings not added due potential overlap',summary=summary,owners=owners),separators=(',',':'),allow_nan=False)+'\n');print(summary)
if __name__=='__main__':main()
