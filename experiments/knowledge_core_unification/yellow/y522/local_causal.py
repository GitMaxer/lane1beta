"""Post-seal same-pre current local tonic intervention vs always-stock.
No use to select a route, only actual committed tick pairs with name/clock
and all exact pre pins/branch input/dose/eligible masks identical.
"""
import argparse,json
from pathlib import Path
from experiments.knowledge_core_unification.yellow.y485.online import digest
def run(doc):
 out=[]
 for a in doc['attempts']:
  A=a['arms']['always_stock'];B=a['arms']['preview_active']
  for x,y in zip(A['records'],B['records']):
   if x['pre_sha']!=y['pre_sha'] or x['pre_rng']!=y['pre_rng']:continue
   for z in range(2):
    ax=x['local_rows'][z];by=y['local_rows'][z];d=x['receipt']['deliveries'][z];e=y['receipt']['deliveries'][z]
    if not ax or not by or not ax['plan'] or not by['plan']:continue
    a0=ax['plan'];b0=by['plan'];al=ax['after'];bl=by['after']
    same=all(digest(ax[k])==digest(by[k]) for k in ('tick','inputs','pool_pre','actual_chem')) and digest(d)==digest(e) and all(a0[k]==b0[k] for k in ('gap','slope','eligible','stock_spike'))
    if same:
     out.append(dict(source=a['source'],tick=ax['tick'][0],zone=z,branch=d['mass'],stock_units=al['actual_extra_units'],active_units=bl['actual_extra_units'],stock_count=al['actual_count'],active_count=bl['actual_count'],stock_event=x['receipt']['events'][z],active_event=y['receipt']['events'][z],stock_qualified=x['receipt']['qualified'][z],active_qualified=y['receipt']['qualified'][z]))
 return out
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();d=run(json.loads(a.archive.read_bytes()));a.out.write_text(json.dumps(d,indent=2));print(json.dumps(d))
