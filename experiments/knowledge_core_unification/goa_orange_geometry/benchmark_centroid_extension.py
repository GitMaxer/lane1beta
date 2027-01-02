"""Frozen centroid-specific external WISDM rule, see GEO09_CENTROID_EXTENSION.md.

Postprocess exact existing per-arm CAL/HELD receipts; do not refit or use
held outcomes for selection. Separate from primary equal-family benchmark.
"""
from pathlib import Path
import argparse,json
import numpy as np


def run(path):
    data=json.loads(path.read_text())
    rows=[]
    for p in data['wisdm']['classification']:
        candidate=max(('clock_segment_centroids','arc_segment_centroids'),key=lambda m:p['rows'][m]['cal_utility'])
        control=p['control_cal_selected'];a=p['rows'][candidate];b=p['rows'][control]
        promoted=a['cal_utility']>b['cal_utility']+.02
        rows.append(dict(seed=p['seed'],source_device=p['source_device'],target_device=p['target_device'],width=p['width'],unknown=p['unknown'],centroid_cal_selected=candidate,control_cal_selected=control,centroid_cal_utility=a['cal_utility'],control_cal_utility=b['cal_utility'],centroid_held_utility=a['held_utility'],control_held_utility=b['held_utility'],centroid_known_top1=a['known_top1'],control_known_top1=b['known_top1'],centroid_held=a['held'],control_held=b['held'],promoted=promoted,guarded_held_utility=a['held_utility'] if promoted else b['held_utility']))
    summary={}
    for source,target,width in sorted({(x['source_device'],x['target_device'],x['width']) for x in rows}):
        rr=[r for r in rows if (r['source_device'],r['target_device'],r['width'])==(source,target,width)]
        summary[f'{source}_to_{target}/{width}D']=dict(panels=len(rr),promoted=sum(r['promoted'] for r in rr),centroid_held_wins=sum(r['centroid_held_utility']>r['control_held_utility'] for r in rr),centroid_mean_cal=float(np.mean([r['centroid_cal_utility'] for r in rr])),control_mean_cal=float(np.mean([r['control_cal_utility'] for r in rr])),centroid_mean_held=float(np.mean([r['centroid_held_utility'] for r in rr])),control_mean_held=float(np.mean([r['control_held_utility'] for r in rr])),guarded_mean_held=float(np.mean([r['guarded_held_utility'] for r in rr])),centroid_known_top1=sum(r['centroid_known_top1'] for r in rr),control_known_top1=sum(r['control_known_top1'] for r in rr),known=sum(r['centroid_held']['known'] for r in rr),unknown=sum(r['centroid_held']['unknown'] for r in rr),centroid_correct=sum(r['centroid_held']['correct_known'] for r in rr),control_correct=sum(r['control_held']['correct_known'] for r in rr),centroid_unknown_refused=sum(r['centroid_held']['refused_unknown'] for r in rr),control_unknown_refused=sum(r['control_held']['refused_unknown'] for r in rr))
    return dict(scope='External WISDM centroid extension fixed before WISDM result inspection; separate from primary equal-family comparison, no HAPT or native activation.',source_sha256=data['wisdm']['source_sha256'],rows=rows,summary=summary)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--results',type=Path,required=True);p.add_argument('--output',type=Path,default=Path(__file__).with_name('GEO09_WISDM_CENTROID_RESULTS.json'));a=p.parse_args()
    r=run(a.results);a.output.write_text(json.dumps(r,indent=2,sort_keys=True)+'\n');print(json.dumps(r['summary'],indent=2))
