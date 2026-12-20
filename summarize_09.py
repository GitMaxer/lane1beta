from pathlib import Path
from statistics import mean
from collections import Counter
import json
R=Path(__file__).resolve().parent/'results'
load=lambda name:json.loads((R/name).read_text())['runs']
corpus,motif,recovery=map(load,['corpus_09.json','motif_09.json','recovery_09.json'])
summary={'corpus':{},'motif':{},'recovery':{},'notes':['Corpus is offline replay of I-08, no new host ticks.','Neutral branches replace only release; no deployment.','Motif graph manually installed, no growth claim.','Recovery starts from recorded ATP/ADO only, other physiology fresh; imposed loads, no cortex.']}
for name in corpus[0]['modes']:
    rows=[x['modes'][name] for x in corpus]
    summary['corpus'][name]={'phases':{p:{k:sum(r['phases'][p][k] for r in rows) for k in ('ticks','base_events','sem_events','prefix_sem_events','opportunity_ticks','qualified_ticks')} for p in ('fit','validation','test')},'decisions':dict(Counter(v['decision'] for r in rows for v in r['selection']['availability'].values())),'validation_status':dict(Counter(v['validation'] for r in rows for v in r['selection']['availability'].values())),'scores':{m:{k:mean(r['scores'][m][k] for r in rows) for k in ('accuracy','balanced_accuracy','loss')} for m in rows[0]['scores']}}
for condition in ('fatigue','recovered'):
    rows=[r for r in motif if r['condition']==condition]
    summary['motif'][condition]={'runs':len(rows),'trajectory_ticks':sum(r['trajectory_ticks'] for r in rows),'test_predictions':sum(r['modes']['actual']['scores']['gated']['n'] for r in rows)}
    for key in ('modes','recheck'):
        m=[r[key]['actual'] for r in rows];summary['motif'][condition][key]={'selected':sum(len(r['selection']['selected']) for r in m),'deferred':sum(len(r['selection']['deferred']) for r in m),'gated_accuracy':mean(r['scores']['gated']['accuracy'] for r in m),'fixed_accuracy':mean(r['scores']['fixed']['accuracy'] for r in m),'all_accuracy':mean(r['scores']['all']['accuracy'] for r in m),'validation_events':sum(r['phases']['validation']['sem_events'] for r in m),'validation_opportunity_ticks':sum(r['phases']['validation']['opportunity_ticks'] for r in m),'validation_base_events':sum(r['phases']['validation']['base_events'] for r in m)}
for k in recovery[0]['runs']:
    rows=[r['runs'][k]['samples'] for r in recovery];summary['recovery'][k]={'samples':[{'ms':a['ms'],**{v:mean([a[v],b[v]]) for v in ('atp','ado','release')}} for a,b in zip(*rows)],'final_phases':[a[-1]['phase'] for a in rows]}
(R/'summary_09.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
print(json.dumps(summary['motif'],indent=2));print({k:v['samples'][-1] for k,v in summary['recovery'].items()})
