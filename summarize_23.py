from pathlib import Path
import json
from statistics import mean
ROOT=Path(__file__).resolve().parent/'results'
def read(name):return json.loads((ROOT/name).read_text())['runs']
r=read('invariant_23.json');v=read('verify_23.json');c=read('controlled_23.json');l=read('legacy_23.json');d=read('diagnostic_23.json');assert r==v
keys=r[0]['scores'];n=sum(x['scores']['zone']['last']['n'] for x in r)
def agg(q):return dict(correct=sum(x['correct'] for x in q),n=sum(x['n'] for x in q),balanced_accuracy_mean=mean(x['balanced_accuracy'] for x in q),nll_mean=mean(x['loss'] for x in q))
s=dict(physical_ticks=sum(x['ticks'] for x in r),physical_episodes=sum(x['awake'] for x in r),heldout_n=n,graph_replay_exact=len(r),array_frames_replayed=sum(x['ticks']*x['arrays'] for x in r),independent_relation_oracle_frames=sum(x['oracle_frames'] for x in l),scores={k:{m:agg([x['scores'][k][m] for x in r]) for m in r[0]['scores'][k]} for k in keys},graphs={k:{m:sum(len(x['graphs'][k][m]) for x in r) for m in r[0]['graphs'][k]} for k in keys},events={k:{m:sum(x['test_events'][k][m] for x in r) for m in r[0]['test_events'][k]} for k in keys},controlled={k:agg([x['scores'][k] for x in c]) for k in c[0]['scores']},legacy={k:agg([x['scores'][k] for x in l]) for k in l[0]['scores']},train_majority_correct=sum(x['train_majority_correct'] for x in l),release_by_stage_mean={k:mean(x['release_by_stage'][k] for x in d) for k in d[0]['release_by_stage']},expression={k:{m:sum(x['streams'][k][m] for x in d) for m in ('target_visits','raw_opportunities','qualified')} for k in keys},test_class_counts=[sum(x['class_counts'][i] for x in r) for i in range(3)],test_gap_counts={g:sum(x['test_gaps'].get(g,0) for x in r) for g in ('12','36','48')})
(ROOT/'summary_23.json').write_text(json.dumps(s,indent=2,allow_nan=False));print(json.dumps(s,indent=2))
