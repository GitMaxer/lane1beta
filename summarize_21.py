"""Aggregate actual I-21 JSON outputs without rounding individual accuracies."""
from pathlib import Path
import json
from statistics import mean
ROOT=Path(__file__).resolve().parent/'results'
a=json.loads((ROOT/'state_coupled_21.json').read_text())['runs'];b=json.loads((ROOT/'temporal_21.json').read_text())['runs'];r=json.loads((ROOT/'replay_temporal_21.json').read_text())['runs']
def aggregate(rs,source):
    n=sum(v['native']['n'] for v in rs);return dict(n=n,correct=sum(v['native']['correct'] for v in rs),accuracy=sum(v['native']['correct'] for v in rs)/n,loss=mean(v['native']['loss'] for v in rs),probes={k:dict(correct=sum(round(v['probes'][k]['accuracy']*v['probes'][k]['n']) for v in rs),accuracy=mean(v['probes'][k]['accuracy'] for v in rs),loss=mean(v['probes'][k]['loss'] for v in rs)) for k in ('zone','mesh','encoded')},awake=sum(v['native']['awake'] for v in rs))
modes={k:aggregate([x['modes'][k] for x in a],k) for k in a[0]['modes']}
interventions={k:aggregate([x['interventions'][k] for x in a],k) for k in a[0]['interventions']}
for k,v in interventions.items():v['delta_nll']=v['loss']-modes['joint']['loss'];v['per_seed_delta_nll']=[x['interventions'][k]['native']['loss']-x['modes']['joint']['native']['loss'] for x in a]
temporal={k:{h:dict(n=sum(x['scores'][k][h]['n'] for x in b),correct=sum(round(x['scores'][k][h]['n']*x['scores'][k][h]['accuracy']) for x in b),accuracy=mean(x['scores'][k][h]['accuracy'] for x in b),loss=mean(x['scores'][k][h]['loss'] for x in b)) for h in ('last_cue','full_prefix')} for k in ('zone','native_mesh','fixed52','sem')}
summary=dict(seeds=[x['seed'] for x in a],modes=modes,interventions=interventions,head_exposure_equal=[x['head_exposure_equal'] for x in a],nonhead_changes={k:{n:sum(x['modes'][k]['changes'][n]['changed'] for x in a) for n in a[0]['modes'][k]['changes']} for k in modes},temporal=temporal,temporal_seeds=[x['seed'] for x in b],temporal_events=sum(x['scores']['sem']['test_events'] for x in b),temporal_last_events=sum(x['scores']['sem']['last_test_events'] for x in b),temporal_awake=sum(x['awake_windows'] for x in b),temporal_ticks=sum(x['physical_ticks'] for x in b),train_ticks=sum(x['train_ticks'] for x in a),virtual_ticks=sum(x['virtual_ticks'] for x in a),exact_restore_sequences=sum(x['exact_restore_sequences'] for x in a),matched_frames=sum(x['matched_frames'] for x in r))
(ROOT/'summary_21.json').write_text(json.dumps(summary,indent=2,allow_nan=False));print(json.dumps(summary,indent=2))
