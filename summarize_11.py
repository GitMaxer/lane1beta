import json
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parent/'results'
raw=json.loads((R/'metabolic_11.json').read_text())['runs']; review=json.loads((R/'review_11.json').read_text())['runs']
assert len(raw)==len(review)==8
out={'host_ticks':sum(x['ticks'] for x in raw),'exact_replay_frames':sum(x['replay_frames'] for x in review),'paired_prefix_exact':all(x['paired_prefix_exact'] for x in review),'modes':{}}
for m in ('off','basal','apical','both'):
    a=[x for x in raw if x['mode']==m];b=[x for x in review if x['mode']==m]
    mean=lambda seq:float(np.mean(seq))
    out['modes'][m]=dict(wake=sum(x['awake_at_boundary'] for x in a),after_release=mean([x['after']['release'] for x in a]),after_atp=mean([x['after']['atp'] for x in a]),after_ado=mean([x['after']['ado'] for x in a]),mean_load=mean([x['rest_mean_load'] for x in a]),mean_effective_load=mean([x['component_means'][5] for x in a]),components=dict(zip(a[0]['component_names'],np.mean([x['component_means'] for x in a],axis=0).tolist())),spikes=sum(x['rest_zone_spikes'] for x in a),sem_events=sum(x['rest_sem_events'] for x in a),max_nrem_release=max(x['max_nrem_release'] for x in b),review_attempts=sum(x['review']['state']['attempts'] for x in b),pending=sum(len(x['review']['state']['pending']) for x in b),test_fully_awake_windows=sum(x['test_fully_awake_windows'] for x in b),test_metrics=[dict(seed=x['seed'],metrics=x['metrics']) for x in a if x['metrics'] is not None],trajectory=[dict(ms=j*500,release=mean([x['samples'][j]['release'] for x in a])) for j in range(7)])
base=out['modes']['off'];both=out['modes']['both'];out['both_reduction']={k:1-both[k]/base[k] for k in ('mean_load','mean_effective_load','spikes')}
(R/'summary_11.json').write_text(json.dumps(out,indent=2,allow_nan=False))
print(json.dumps(out,indent=2))
