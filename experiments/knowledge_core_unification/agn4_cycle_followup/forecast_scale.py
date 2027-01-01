"""Frozen 2×32 forecaster out-of-shape probe. Size-normalization ablation
for the absolute past cell-count features only. No retraining or held event.
"""
import argparse,json,copy
from pathlib import Path
from forecast_fit import selectors,qual,scores,top

def run(model,panel):
    if panel['seed'] in model['train_seeds'] or panel['neurons']==32:raise ValueError('independent shape required')
    raw=selectors(model,panel);p=copy.deepcopy(panel);factor=panel['neurons']/32.
    for r in p['rows']:
        for name in ('past_spikes','past_reach','past_up','past_down'):
            r['features'][p['features'].index(name)]/=factor
    raw['size_normalized']=top(scores(model['model'],p['rows']),p['rows'])
    return dict(seed=panel['seed'],columns=panel['columns'],neurons=panel['neurons'],selectors=raw,qualification={k:qual(panel['rows'],v) for k,v in raw.items()})
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--model',type=Path,required=True);p.add_argument('paths',nargs='+',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args();m=json.loads(a.model.read_text());a.output.write_text(json.dumps([run(m,json.loads(p.read_text())) for p in a.paths],indent=2,allow_nan=False))
