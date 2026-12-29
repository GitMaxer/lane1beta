import json,sys,collections,statistics
from pathlib import Path
d=json.loads(Path(sys.argv[1]).read_text())
s={'physical_ticks':d['physical_ticks'],'local_swr':dict(cases=len(d['local_swr']),weights_exact=sum(r['exact_weights'] for r in d['local_swr']),changed=sum(r['changed'] for r in d['local_swr']),accepted=sum(r['report']['accepted'] for r in d['local_swr']),skipped=sum(r['report']['skipped'] for r in d['local_swr'])),'banks':[],'oracle':{},'queries':{}}
for b in d['banks']:
 s['banks'].append(dict(seed=b['seed'],schedule=b['schedule'],classes=b['audit']['link_classes'],native_expected=b['swr_expected']['native']['expected_proven'],candidate_expected=b['swr_expected']['candidate']['expected_proven'],attested_edges=len(b['graph']['next'])))
for sch in ('grouped','interleaved','shuffled','all'):
 x=[r for r in d['oracle'] if sch=='all' or r['schedule']==sch]
 s['oracle'][sch]={'n':len(x),'stock_fidelity_one':sum(r['stock_fidelity']==1. for r in x)}
 for k in ('stock','candidate'):
  s['oracle'][sch][k]={'exact':sum(r[k]['exact'] for r in x),'seed_correct':sum(r[k]['seed_correct'] for r in x),'edges':dict(collections.Counter(e for r in x for e in r[k]['edge_types'])),'three_event_exact':sum(r[k]['exact'] and len(r['target'])==3 for r in x),'three_event_n':sum(len(r['target'])==3 for r in x)}
 s['queries'][sch]={}
 for state in ('central','low','high','unknown','all'):
  q=[r for r in d['queries'] if (sch=='all' or r['schedule']==sch) and (state=='all' or r['state']==state)]
  known=[r for r in q if r['target']];und=[r for r in q if not r['target']]
  s['queries'][sch][state]=dict(n=len(q),licensed=len(known),undetermined=len(und),stock_exact=sum(r['stock']['exact'] for r in known),stock_seed_correct=sum(r['stock']['seed_correct'] for r in known),target_in_top5=sum(r['target'][0] in r['returned'] for r in known),candidate_exact=sum(r['candidate']['exact'] for r in known),candidate_false=sum(r['admitted'] is not None for r in und),candidate_licensed_wrong=sum(r['admitted'] is not None and r['admitted']!=r['target'][0] for r in known),stock_unlicensed_replayed=sum(bool(r['stock']['ids']) for r in und),stock_fidelity_one=sum(r['stock_fidelity']==1. for r in q))
s['candidate_native_gamma_steps']=sum(r['receipt']['gamma_steps'] for r in d['oracle']+d['queries'])
s['candidate_native_fillers']=sum(r['receipt']['fillers'] for r in d['oracle']+d['queries'])
s['candidate_native_correct_fillers']=sum(r['receipt']['correct'] for r in d['oracle']+d['queries'])
print(json.dumps(s,indent=2))
