"""Actual archived decoder failure taxonomy, no score reconstruction."""
import json,sys,hashlib,statistics,collections
from pathlib import Path
EOS=50256
def classify(v):
 r=v.get('rows',[])
 if v['correct']:return 'exact_complete'
 if not r:return 'no_decoder_row'
 f=r[0];target=f.get('target')
 if not f['eventful']:return 'first_eventless'
 if f['winner']==EOS and target!=EOS:return 'immediate_eos'
 if target!=f['winner']:
  if target is not None and any(x['winner']==target for x in r[1:]):return 'prefix_intrusion_correct_content_later'
  return 'wrong_onset'
 return 'continuation_or_termination'
def summarize(values):
 c=collections.Counter();m=collections.defaultdict(list);e=collections.defaultdict(list);eventful=0
 for v in values:
  k=classify(v);c[k]+=1
  if v.get('rows'):
   f=v['rows'][0];eventful+=bool(f['eventful'])
   if f['eventful']and f.get('target_margin')is not None:m[k].append(float(f['target_margin']))
   if f['eventful']and f.get('target_minus_eos')is not None:e[k].append(float(f['target_minus_eos']))
 return dict(n=len(values),eventful_first=eventful,categories=dict(sorted(c.items())),median_full_margin={k:statistics.median(v)for k,v in m.items()},median_target_minus_eos={k:statistics.median(v)for k,v in e.items()})
def read(path):
 raw=path.read_bytes();x=json.loads(raw);assert x['status']=='complete'and x['root_restored'];return x,hashlib.sha256(raw).hexdigest()
def run(b):
 out=[]
 for seed in(8921,9081,9083):
  x,sha=read(b/f'HDC22_NATIVE_{seed}.json')
  for arm,y in x['B_arms'].items():
   for phase,z in y['evaluations'].items():
    for cohort,ids in [('old',x['A']+x['AH']),('new',x['B']+x['BH'])]:
     out.append(dict(experiment='HDC22',seed=seed,arm=arm,phase=phase,cohort=cohort,source_sha=sha,**summarize([z[s]for s in ids])))
   out.append(dict(experiment='HDC22',seed=seed,arm=arm,phase='negative',cohort='negative',source_sha=sha,**summarize(list(y['negative'].values()))))
 for seed in(9121,9123):
  x,sha=read(b/f'HDC27_NATIVE_{seed}.json')
  for cohort in('train','held'):
   out.append(dict(experiment='HDC27',seed=seed,arm='stock',phase='final',cohort=cohort,source_sha=sha,**summarize([x['actual_free_eval'][s]for s in x[cohort]])))
  if seed==9123:
   for arm,y in x['current_history_lifecycle']['phase_probe']['arms'].items():
    out.append(dict(experiment='HDC130',seed=seed,arm=arm,phase='final',cohort='fixed_phase_panel',source_sha=sha,**summarize(list(y['evaluations'].values()))))
 for seed in(13601,):
  x,sha=read(b/f'HDC136_NATIVE_{seed}.json')
  for arm,y in x['arms'].items():
   for cohort,ids in [('train',x['panel'][:4]),('held',x['panel'][4:])]:
    out.append(dict(experiment='HDC136',seed=seed,arm=arm,phase='final',cohort=cohort,source_sha=sha,**summarize([y['evaluations'][s]for s in ids])))
  out.append(dict(experiment='HDC136',seed=seed,arm='bound',phase='negative',cohort='negative',source_sha=sha,**summarize(list(x['negative'].values()))))
 return dict(status='complete',rows=out,no_pooled_independence=True)
if __name__=='__main__':Path(sys.argv[2]).write_text(json.dumps(run(Path(sys.argv[1])),indent=2))
