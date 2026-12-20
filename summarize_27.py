"""Summarize measured results only; no pooled significance claim across distinct protocols."""
from pathlib import Path
import json
import numpy as np
R=Path(__file__).resolve().parent/'results'

def aggregate(entries):
    modes=entries[0]['scores'];out={}
    for m in modes:
        a=[e['scores'][m] for e in entries];aw=[v['awake'] for v in a if v['awake'] is not None]
        result=dict(correct=sum(v['all']['correct'] for v in a),n=sum(v['all']['n'] for v in a),nll=float(np.average([v['all']['loss'] for v in a],weights=[v['all']['n'] for v in a])),awake_correct=sum(v['correct'] for v in aw),awake_n=sum(v['n'] for v in aw))
        if 'test_support_fraction' in a[0]:result['support_fraction']=float(np.average([v['test_support_fraction'] for v in a],weights=[v['all']['n'] for v in a]))
        if 'bytes' in a[0]:result['map_bytes_each']=[v['bytes'] for v in a]
        out[m]=result
    return dict(scores=out,chosen=[e['chosen'] for e in entries],reference_bytes_each=[e['reference_bytes'] for e in entries])

def main():
    c=json.loads((R/'controlled_27.json').read_text());a=json.loads((R/'contextual_27.json').read_text());b=json.loads((R/'rolling_27.json').read_text());cap=json.loads((R/'capture_27.json').read_text());rollcap=json.loads((R/'rolling_capture_27.json').read_text());reps=('all192','variance52','functional52')
    controlled={m:dict(correct=sum(r['scores'][m]['correct'] for r in c['runs']),n=120,mse=float(np.mean([r['scores'][m]['mse'] for r in c['runs']]))) for m in c['runs'][0]['scores']}
    initial={k:aggregate([r['representations'][k] for r in a['runs']]) for k in reps}
    rolling={str(j):{k:{p:aggregate([r['blocks'][str(j)]['representations'][k][p] for r in b['runs']]) for p in ('frozen','rolling')} for k in reps} for j in (0,1)}
    out=dict(controlled=controlled,initial=initial,rolling=rolling,physical_ticks=sum(r['ticks'] for r in cap['runs']+rollcap['runs']),physical_seeds=[r['seed'] for r in cap['runs']+rollcap['runs']],awake_tests=sum(r['awake']['held'] for r in cap['runs'])+sum(r['awake']['held0']+r['awake']['held1'] for r in rollcap['runs']),held_tests=120,oracle_frames=a['oracle_frames']+b['oracle_frames'],sleep_ticks=sum(r['sleep_ticks'] for r in cap['runs']+rollcap['runs']),all_woke=all(r['woke'] for r in cap['runs']+rollcap['runs']),tests=186,notes='Diagnostic feature maps only; all fits use past own-reference responses; no ATP cost accounting, no actual receptor changes, no native decoder takeover, no autonomous cue scheduling. Rolling and initial protocols distinct. Phase audit in capture JSON.')
    (R/'summary_27.json').write_text(json.dumps(out,indent=2,allow_nan=False));print('physical ticks',out['physical_ticks'],'awake',out['awake_tests'],'sleep',out['sleep_ticks']);print('rolling second block')
    for k in reps:
        print(k,{p:{m:(a['correct'],round(a['nll'],4),a.get('support_fraction')) for m,a in v['scores'].items()} for p,v in rolling['1'][k].items()})
if __name__=='__main__':main()
