"""Summarize measured I-06 data, without recomputing or selecting test examples."""
from pathlib import Path
import json
from statistics import mean
ROOT=Path(__file__).resolve().parent/'results'
def read(n):return json.loads((ROOT/n).read_text())['runs']
matched=read('integration_06.json');continuous=read('continuous_06.json');replay=read('replay_continuous_06.json');branches=read('replay_branch_06.json');sem=read('sem_06.json')
def avg(rs,fn):return mean(fn(r) for r in rs)
m={};c={};q={}
for d in (4,12):
 for mode in ('legacy','center_fast_gain'):
  a=[r for r in matched if r['dwell']==d and r['mode']==mode]
  m[f'{d}_{mode}']={k:{'raw_accuracy':avg(a,lambda r:r['results'][k]['test']['accuracy']),'distinct_per_context':mean(x for r in a for x in r['results'][k]['test']['distinct']),'pair_rms':avg(a,lambda r:r['results'][k]['test']['mean_pair_rms']),'mean':avg(a,lambda r:r['results'][k]['test']['mean']),**({'temporal_accuracy':avg(a,lambda r:r['results'][k]['temporal_test']['accuracy'])} if 'temporal_test' in a[0]['results'][k] else {})} for k in a[0]['results']}
for mode in ('legacy','center_fast_gain'):
 a=[r for r in continuous if r['mode']==mode];b=[r for r in replay if r['mode']==mode]
 c[mode]={k:{'raw_accuracy':avg(a,lambda r:r['results'][k]['test']['accuracy']),**({'temporal_accuracy':avg(a,lambda r:r['results'][k]['temporal']['test']['accuracy']),'active_frames':sum(r['results'][k]['test']['active_frames'] for r in a)} if k!='vsa' else {})} for k in a[0]['results']}
 q[mode]={'release_train':avg(b,lambda r:r['release_train']),'release_test':avg(b,lambda r:r['release_test']),'variants':{k:{'raw_accuracy':avg(b,lambda r:r['results'][k]['raw']['accuracy']),'temporal_accuracy':avg(b,lambda r:r['results'][k]['temporal']['accuracy']),'active_frames':sum(r['results'][k]['active_frames'] for r in b)} for k in b[0]['results']}}
s={'variants':{k:{'raw_accuracy':avg(sem,lambda r:r['results'][k]['raw']['accuracy']),'temporal_accuracy':avg(sem,lambda r:r['results'][k]['temporal']['accuracy'])} for k in sem[0]['results']},'test_sem_events':[r['sem_test_events'] for r in sem],'graphs':[r['graph'] for r in sem]}
out={'protocol':'Matched-state current-token recognition and continuous current-token recognition, fresh reduced CPU 3x64 hosts, not generation.','matched':m,'matched_runs':len(matched),'matched_physical_ticks':sum(r['physical_ticks'] for r in matched),'rollbacks':sum(r['rollbacks'] for r in matched),'continuous':c,'continuous_runs':len(continuous),'continuous_physical_ticks':sum(r['ticks'] for r in continuous),'continuous_offline':q,'sem_posthoc':s,'branch_reproduced_frames':sum(r['matched_frames'] for r in branches),'continuous_reproduced_frames':sum(r['matched_frames'] for r in replay),'continuous_graphs_equal':sum(r['graph_equal'] for r in replay),'tests':58}
(ROOT/'summary_06.json').write_text(json.dumps(out,indent=2,allow_nan=False))
