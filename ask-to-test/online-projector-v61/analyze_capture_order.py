"""Recompute actual fit/rollout order results; use exactly one completed owner run per seed."""
import argparse,collections,gzip,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('inputs',type=Path,nargs='+');a=p.parse_args()
def read(path):
 with (gzip.open(path,'rt') if str(path).endswith('.gz') else open(path))as f:return [json.loads(l)for l in f if l.strip()]
attempts=[read(p)for p in a.inputs];completed={};partial=[]
for n,rs in enumerate(attempts):
 for seed in sorted({r['seed']for r in rs if 'seed'in r}):
  sub=[r for r in rs if r.get('seed')==seed]
  if any(r['stage']=='seed_summary'for r in sub):
   assert seed not in completed;completed[seed]=sub
  else:partial.append({'attempt':n,'seed':seed,'stage_counts':dict(collections.Counter(r['stage']for r in sub))})
def key(r):return r['law'],r['eta'],r['order']
overlap=[]
for n,rs in enumerate(attempts):
 for item in partial:
  if item["attempt"]!=n or item["seed"]not in completed:continue
  rows=[r for r in rs if r.get("seed")==item["seed"]];against=completed[item["seed"]][:len(rows)]
  assert rows==against
  overlap.append({"seed":item["seed"],"partial_attempt":n,"identical_repeated_receipts":len(rows)})
summary=[]
for seed,rs in sorted(completed.items()):
 fit={key(r):r for r in rs if r['stage']=='fit'};free={key(r):r['actual_rollout']for r in rs if r['stage']=='native_free'}
 assert len(fit)==len(free)==10 and set(fit)==set(free)
 baseline=free[('ridge',1,'chronological')];by={r['case_id']:r for r in baseline['rows']}
 caps=[r for r in rs if r['stage']=='capture'];geo=next(r for r in rs if r['stage']=='feature_geometry')
 for k,f in fit.items():
  g=free[k];assert {r['case_id']for r in g['rows']}==set(by)
  cmp=[r for r in g['rows']if r['decision_ids']!=by[r['case_id']]['decision_ids']]
  result={'seed':seed,'law':k[0],'eta':k[1],'order':k[2],'observations':f['observations'],'teacher_correct':f['teacher_argmax_correct'],'fit_W_delta_vs_ridge':f['max_W_delta_ridge'],'fit_score_delta_vs_ridge':f['max_fit_score_delta_ridge'],
      'projector_sha':f['W_sha'],'free_cases':g['cases'],'free_exact':g['exact'],'free_first_correct':g['first_correct'],'free_learned_eos':g['learned_eos'],'free_eventless':g['eventless'],'free_physical_ticks':g['physical_ticks'],'native_rollout_rows_equal_ridge':sum(r==by[r['case_id']]for r in g['rows']),'changed_decision_sequences_vs_ridge':len(cmp)}
  summary.append(result)
 print('',end='')
print(json.dumps({'completed_seeds':list(completed),'partial_attempts':partial,'partial_overlap_exact':overlap,'owner_geometry':[{'seed':s,'observations':next(r for r in rs if r['stage']=='feature_geometry'),'teacher_physical_ticks':sum(r['physical_ticks']for r in rs if r['stage']=='capture'),'actual_eventful':sum(r['eventful']for r in rs if r['stage']=='capture'),'actual_eventless':sum(r['eventless']for r in rs if r['stage']=='capture')}for s,rs in completed.items()],'actual_results':summary},indent=2))
