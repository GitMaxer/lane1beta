"""M286 fixed hypervector nonlinear grouped state vs raw linear composition.
Same actual source observations, FIT group weighting and actor-independent
CAL/LAMBDA selection. All held recursive forecasts from initial prior only.
No external labels, no native output or direct evidence writes.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
from .benchmark_kit_motion_caption import rows
from .benchmark_grouped_temporal_composition import sequences,temporal_models
from .hdc_grouped_temporal_field import HDCGroupedTemporalField

def run(seed,seq):
    owner,models,by_pred,preds,z,q,w,sets,fi,ca,he,receipts=temporal_models(seed,seq);r=tuple(by_pred[preds[0]]);out={}
    def loss(a,b):return float(np.average(np.mean((a-b)**2,axis=1),weights=w))
    for kind,width in [('raw',128),('hdc',128),('hdc',256),('hdc',512),('hybrid',128),('hybrid',256),('hybrid',512)]:
        t=time.perf_counter();m=HDCGroupedTemporalField(owner,r,expected_generation=owner.digest(),scope='kit-motion-compose',context='equal-duration-075s-window-v1',predicate=preds[0],seed=seed+286001,kind=kind,width=width);elapsed=time.perf_counter()-t;current=q.copy();h=[]
        for j in (1,2,3):current=m.predict(owner,current,expected_generation=owner.digest());h.append(loss(current,z[:,j]))
        out[f'{kind}{width}']=dict(held=h,cal_loss=m.cal_loss,ridge=m.ridge,fit_seconds=elapsed,feature_width=m._W.shape[0],source_receipts=len(r),fit_groups=m.fit_groups)
    selected=min(out,key=lambda k:out[k]['cal_loss'])
    return dict(seed=seed,held_sequences=len(he),groups=[len(x) for x in sets],source_receipts=len(r),prior=[loss(q,z[:,j]) for j in (1,2,3)],cal_selected=selected,arms=out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--limit',type=int);p.add_argument('--out',type=Path,required=True);a=p.parse_args();rs,manifest=rows(a.assets,a.limit);seq=sequences(rs);panels=[]
    for seed in (286101,286111,286121,286131,286141,286151):
        q=run(seed,seq);panels.append(q);print(q,flush=True)
    a.out.write_text(json.dumps(dict(scope='actual grouped HKB temporal composition, fixed raw/nonlinear bipolar/hybrid feature comparisons and independent CAL, no symbolic binding/native claim',source='https://doi.org/10.1089/big.2016.0028',manifest=manifest,total_sequences=len(seq),panels=panels,complete=True),indent=2,sort_keys=True)+'\n')
