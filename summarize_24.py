"""Summarize saved run records; never refit on test labels."""
from pathlib import Path
from statistics import mean
import json,numpy as np
R=Path(__file__).resolve().parent/'results'
def read(n):return json.loads((R/n).read_text())['runs']
def agg(r):
    out=dict(ticks=sum(x['ticks'] for x in r),awake_episodes=sum(x['awake'] for x in r),test_n=sum(x['scores']['zone']['recency']['n'] for x in r),majority_correct=sum(x['train_majority_correct'] for x in r),oracle_frames=sum(x['oracle_frames'] for x in r),scores={},expression={},fec={},source_overlap=[x['source_overlap'] for x in r],release_by_stage={s:{k:mean(x['release_by_stage'][s][k] for x in r) for k in ('original','reserve')} for s in ('growth','fit','test')})
    for k in r[0]['scores']:
        out['scores'][k]={m:dict(correct=sum(x['scores'][k][m]['correct'] for x in r),n=sum(x['scores'][k][m]['n'] for x in r),loss_mean=mean(x['scores'][k][m]['loss'] for x in r),balanced_accuracy_mean=mean(x['scores'][k][m]['balanced_accuracy'] for x in r)) for m in r[0]['scores'][k]}
        out['expression'][k]={s:{m:sum(x['expression'][k][s][m] for x in r) for m in ('inputs','outputs','same_tick','without_current_source','active_ports')} for s in ('growth','fit','test')}
        if 'fec' in r[0]['expression'][k]:out['fec'][k]={m:sum(x['expression'][k]['fec'][m] for x in r) for m in ('chosen','relations','relation_events_final')}
    return out
r=read('compilation_24.json');v=read('verify_24.json');assert r==v
h=read('historical_24.json');s=dict(main=agg(r),historical=agg(h),replayed_array_frames=sum(x['arrays']*x['ticks'] for x in r),replayed_graphs=len(r),exact_selected_streams={})
for prefix,runs in [('compilation24',r),('invariant23',h)]:
    for x in runs:
        with np.load(R/f'{prefix}_{x["seed"]}_i24.npz',allow_pickle=False) as z:
            for k in ('variance','stable'):
                s['exact_selected_streams'][f'{prefix}_{x["seed"]}_{k}']=bool(np.array_equal(z[k+'_raw_base'],z[k+'_reserve_base']))
if (R/'sleep_compilation_24.json').exists():
    sl=read('sleep_compilation_24.json');s['sleep']={'seeds':[x['seed'] for x in sl],'exact_prefixes':sum(x['exact_prefix'] for x in sl),'actual_ticks':sum(x['prefix_ticks']+sum(b['rest_ticks']+b['test_ticks'] for b in x['branches'].values()) for x in sl),'branches':{}}
    for k in ('immediate','sleep'):
        bs=[x['branches'][k] for x in sl];names=set.intersection(*(set(b['scores']) for b in bs));s['sleep']['branches'][k]=dict(awake=sum(b['awake_at_boundary'] for b in bs),test_awake=sum(b['test_awake'] for b in bs),rest_ticks=sum(b['rest_ticks'] for b in bs),release_after_mean=mean(b['after']['release'] for b in bs),scores={name:dict(correct=sum(b['scores'][name]['correct'] for b in bs),n=sum(b['scores'][name]['n'] for b in bs),loss_mean=mean(b['scores'][name]['loss'] for b in bs)) for name in sorted(names)},expression={name:{m:sum(b['expression'][name][m] for b in bs) for m in ('test_inputs','test_outputs','same_tick','relation_events_final')} for name in ('raw','standard','reserve')})
if 'sleep' in s and (R/'sleep_diagnostic_24.json').exists():
    d=read('sleep_diagnostic_24.json');s['sleep']['misses']={mode:{k:{m:sum(x[m] for x in d if x['mode']==mode and x['compiler']==k) for m in ('miss_refractory','miss_threshold','extra_without_source')} for k in ('standard','reserve')} for mode in ('immediate','sleep')}
(R/'summary_24.json').write_text(json.dumps(s,indent=2,allow_nan=False));print(json.dumps(s,indent=2))
