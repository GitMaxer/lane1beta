"""Summarize physical and controlled experiments from recorded results."""
import json
from pathlib import Path
R=Path(__file__).parent/'results'
def load(name):return json.loads((R/name).read_text())
r=load('relational_25.json')['runs'];c=load('controlled_25.json')['runs'];capture=load('capture_25.json');verify=load('verify_25.json')
def aggregate(rows):
    return {k:dict(correct=sum(x[k]['correct'] for x in rows),n=sum(x[k]['n'] for x in rows),mean_nll=sum(x[k]['loss'] for x in rows)/len(rows)) for k in rows[0]}
s={}
for mode in ('immediate','sleep'):
    branches=[x['branches'][mode] for x in r];s[mode]={'scores':{k:aggregate([b['scores'][k]['scores'] for b in branches]) for k in ('zone','raw52','reserve52')},'transfer':{k:sum(b['transfer'][k] for b in branches) for k in branches[0]['transfer']},'majority':sum(b['majority'] for b in branches),'pair_selected':{k:sum(len(b['scores'][k]['pair_ids']) for b in branches) for k in ('zone','raw52','reserve52')},'order_states':{k:sum(b['scores'][k]['active_order'] for b in branches) for k in ('zone','raw52','reserve52')}}
recorded=sum(b['ticks'] for x in r for b in x['branches'].values());prefix=sum(x['immediate']['prefix'] for x in capture['runs']);out=dict(physical_executed_ticks=recorded-prefix,recorded_branch_ticks=recorded,duplicated_prefix_ticks=prefix,controlled_ticks=sum(x['frames'] for x in c),physical_seeds=capture['seeds'],controlled_seeds=[x['seed'] for x in c],natural_wakes=sum(x['sleep']['woke'] for x in capture['runs']),controlled=aggregate([x['scores'] for x in c]),controlled_pairs_selected=[x['pair_ids'] for x in c],physical=s,verification=verify,limits='Diagnostic readouts and nonspiking order states; no production mesh replacement, no matched-duration awake control, no language or autonomous action test. Candidate counts dense in calibration. Greedy pair validation small; no physical resource accounting.')
(R/'summary_25.json').write_text(json.dumps(out,indent=2,allow_nan=False))
