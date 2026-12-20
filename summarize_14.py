"""Summarize paired I-14 results; assert matched acquisition and transfer controls."""
from pathlib import Path
import json,statistics
P=Path(__file__).resolve().parent/'results'
runs=json.loads((P/'consolidation_14.json').read_text())['runs'];audit=json.loads((P/'audit_14.json').read_text())
seeds=sorted({r['seed'] for r in runs});modes=('capture','replay_zero','rest_only');pairs=[]
for seed in seeds:
    a,b,c=[next(r for r in runs if r['seed']==seed and r['mode']==m) for m in modes]
    assert len({r['learned_hash'] for r in (a,b,c)})==1
    assert a['before']==b['before']==c['before'];assert a['after']==b['after']
    assert a['posttest']['predictions']==b['posttest']['predictions']
    assert a['effective_shift_l1']==b['effective_shift_l1']==c['effective_shift_l1']==0
    assert all(r['posttest']['awake_windows']==r['posttest']['n'] for r in (a,b,c))
    prev=0.;productive=0
    for e in a['events']:
        val=e['stats']['applied_transfer_l1'];productive+=int(val>prev);prev=val
    pairs.append(dict(seed=seed,matching_tags=a['replay']['matching_synapses'],applied_transfer_l1=a['replay']['applied_transfer_l1'],productive_replays=productive,replays=a['replay']['events'],same_prediction=True,queue_remaining=a['queue_remaining']))
summary={m:dict(correct=sum(r['posttest']['correct'] for r in runs if r['mode']==m),n=sum(r['posttest']['n'] for r in runs if r['mode']==m),ablate_correct=sum(r['postablate']['correct'] for r in runs if r['mode']==m),pre_correct=sum(r['pretest']['correct'] for r in runs if r['mode']==m),mean_load=statistics.mean(r['mean_load'] for r in runs if r['mode']==m),mean_wake_release=statistics.mean(r['after']['release'] for r in runs if r['mode']==m)) for m in modes}
result=dict(seeds=seeds,pairs=pairs,summary=summary,awake_runs=sum(r['after']['phase']=='awake' for r in runs),committed_ticks=sum(r['after']['tick'] for r in runs),diagnostic_ticks=sum(12*sum(r[k]['n'] for k in ('pretest','preablate','posttest','postablate')) for r in runs),audit=audit['report'],audit_ticks=12*audit['training_windows']+audit['sleep_ticks'],tests=108)
(P/'summary_14.json').write_text(json.dumps(result,indent=2,allow_nan=False));print(json.dumps(result,indent=2))
