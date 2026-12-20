import json
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parent/'results'
def read(n):return json.loads((R/n).read_text())
def agg(v):
    n=sum(a['n'] for a in v);return dict(correct=sum(a['correct'] for a in v),n=n,mean_nll=sum(a['loss']*a['n'] for a in v)/n)
def group(v):
    out={k:agg([a[k] for a in v]) for k in ('fixed','new_head','fixed_equal_count')};out['majority']=dict(correct=sum(a['majority'] for a in v),n=out['fixed']['n']);out.update({k:agg([a['maps'][k]['score'] for a in v]) for k in v[0]['maps']});out['feature_mse_fixed']=float(np.mean([a['feature_mse_fixed'] for a in v]));out['feature_mse_paired']=float(np.mean([a['maps']['paired']['feature_mse'] for a in v]));out['paired_payload_bytes']=v[0]['maps']['paired']['bytes'];return out
full=read('alignment_26.json');early=read('early_26.json');reset=read('reset_alignment_26.json');rc=read('reset_capture_26.json');hist=read('historical_26.json');control=read('controlled_26.json')
out=dict(continuous_ticks=full['executed_host_ticks'],continuous_oracle_frames=full['oracle_frames'],reset_ticks=sum(x['executed'] for x in rc['runs']),exact_trial_starts=sum(x['exact_trial_starts'] for x in rc['runs']),controlled=group([x['result'] for x in control['runs']]),historical={m:group([x['branches'][m] for x in hist['runs']]) for m in ('immediate','sleep')},continuous={},early={},reset={},phase_counts={})
for m in ('immediate','sleep','quiet'):
    out['continuous'][m]={n:group([x['branches'][m]['scores'][n] for x in full['runs']]) for n in ('all192','variance52','functional52')};out['phase_counts'][m]={k:{p:sum(x['branches'][m][k][p] for x in full['runs']) for p in ('awake','nrem','rem')} for k in ('rest_phases','anchor_phases','test_phases')}
for m in ('immediate','sleep'):
    out['early'][m]={n:group([x['branches'][m]['scores'][n] for x in early['runs']]) for n in ('all192','variance52','functional52')};out['reset'][m]={n:group([x['branches'][m][n] for x in reset['runs']]) for n in ('all192','functional52')};assert all(x['branches'][m]['awake_test']==12 and x['branches'][m]['awake_anchor']==12 for x in early['runs'])
out['total_executed_ticks']=out['continuous_ticks']+out['reset_ticks']
(R/'summary_26.json').write_text(json.dumps(out,indent=2,allow_nan=False))
for k in ('continuous_ticks','reset_ticks','total_executed_ticks','continuous_oracle_frames','exact_trial_starts','phase_counts'):print(k,out[k])
for k in ('continuous','early','reset'):
 for m in out[k]:
  print(k,m, {n:{t:v['correct'] for t,v in a.items() if isinstance(v,dict) and 'correct' in v} for n,a in out[k][m].items()})
