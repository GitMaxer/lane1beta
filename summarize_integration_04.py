"""Summarize measured I-04 results without rounding away per-seed evidence."""
import json,statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parent/'results'
def read(name):return json.loads((ROOT/name).read_text())['runs']
def mean(x):return statistics.mean(x)
summary={}
diags=read('diagnostics_04.json')
for mode,name in [('continuous','integration_04.json'),('phase_reset','reset_04.json')]:
    rows=read(name);ds=[r for r in diags if r['reset_phases']==(mode=='phase_reset')]
    result=dict(seeds=[r['seed'] for r in rows],runs=len(rows),host_ticks=sum(r['ticks'] for r in rows),test_prefixes=sum(r['counts']['test'] for r in rows),graphs=[len(r['graph'][0]) for r in rows],graph_level2=[sum(e['level']==1 for e in r['graph'][0]) for r in rows],host_unchanged_during_readout=all(r['host_unchanged_by_probe'] for r in rows),exact_fixed_frames=sum(r['exact_fixed'] for r in ds),exact_adaptive_frames=sum(r['exact_adaptive'] for r in ds),exact_graphs=sum(r['exact_graph'] for r in ds),exact_prefix_head_reproductions=3*sum(r['exact_prefix_heads'] for r in ds))
    result['readouts']={k:dict(train_accuracy=mean(r['results'][k]['train']['accuracy'] for r in rows),test_accuracy=mean(r['results'][k]['test']['accuracy'] for r in rows),test_loss=mean(r['results'][k]['test']['loss'] for r in rows),per_seed=[r['results'][k]['test']['accuracy'] for r in rows]) for k in rows[0]['results']}
    result['diagnostics']={k:dict(test_accuracy=mean(r['diagnostics'][k]['test']['accuracy'] for r in ds),per_seed=[r['diagnostics'][k]['test']['accuracy'] for r in ds]) for k in ds[0]['diagnostics']}
    result['phases']={}
    for ph in ('calibration','train','test'):
        a=[r['phase_stats'][ph] for r in ds];result['phases'][ph]=dict(ticks=sum(r['ticks'] for r in a),mean_atp=mean(r['mean_atp'] for r in a),mean_ado=mean(r['mean_ado'] for r in a),mean_release=mean(r['mean_release'] for r in a),source_spikes=sum(r['source_spikes'] for r in a),sem_spikes=sum(r['sem_spikes'] for r in a),outputs={k:{v:sum(r['outputs'][k][v] for r in a) for v in ('nonzero_frames','nonzero_values')} for k in a[0]['outputs']})
    summary[mode]=result
summary['decision']='Do not switch the production decoder to SCCO. Reduced untrained cortex, diagnostic miniature vocabulary; no robust held-out language generalization for tested readouts. Neutral chemistry recovers many output events but not accuracy. Next: train/validate host representations, calibrate chemistry and only then compare learned SCCO tissue.'
(ROOT/'summary_04.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
