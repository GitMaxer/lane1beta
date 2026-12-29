import json,sys,statistics
from pathlib import Path
d=json.loads(Path(sys.argv[1]).read_text())
s=dict(physical_ticks=d['physical_ticks'],queries=len(d['observations']),banks=[dict(seed=b['seed'],schedule=b['schedule'],scenario=b['scenario'],resident=b['resident'],live=len(b['live']),eligible=len(b['eligible']),edges=len(b['expected_edges']),stock_memberships=b['stock_memberships'],aux_memberships=b['aux_memberships']) for b in d['banks']],scenarios={})
for scenario in ('full','dht12','replay12','both12','all'):
 s['scenarios'][scenario]={}
 for state in ('central','low','high','unknown','all'):
  xs=[r for r in d['observations'] if (scenario=='all' or r['scenario']==scenario) and (state=='all' or r['state']==state)]
  live=[r for r in xs if r['live_target'] is not None]
  missing=[r for r in xs if r['licensed'] is not None and r['live_target'] is None]
  ambiguous=[r for r in xs if r['licensed'] is None]
  group=dict(n=len(xs),eligible=len(live),absent=len(missing),ambiguous_or_unknown=len(ambiguous),arms={})
  for arm in ('stock','anchor','ordered'):
   a=lambda r:r['arms'][arm]
   group['arms'][arm]=dict(top1=sum(bool(a(r)['returned']) and a(r)['returned'][0]==r['live_target'] for r in live),top5=sum(r['live_target'] in a(r)['returned'] for r in live),admitted_correct=sum(a(r)['admitted']==r['live_target'] for r in live),wrong_live=sum(a(r)['admitted'] is not None and a(r)['admitted']!=r['live_target'] for r in live),admitted_absent=sum(a(r)['admitted'] is not None for r in missing),admitted_ambiguous=sum(a(r)['admitted'] is not None for r in ambiguous),exact_paths=sum(p['metrics']['exact'] for r in live for p in a(r)['directions'].values()),false_edges=sum(e!='correct' for r in xs for p in a(r)['directions'].values() for e in p['metrics']['edge_types']),inspected=statistics.mean(a(r)['inspected'] for r in xs),gamma_steps=sum(p['receipt']['gamma_steps'] for r in xs for p in a(r)['directions'].values()),fillers=sum(p['receipt']['fillers'] for r in xs for p in a(r)['directions'].values()),correct_fillers=sum(p['receipt']['correct'] for r in xs for p in a(r)['directions'].values()))
  s['scenarios'][scenario][state]=group
print(json.dumps(s,indent=2))
