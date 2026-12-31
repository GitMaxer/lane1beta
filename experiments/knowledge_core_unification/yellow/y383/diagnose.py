"""Exact archived paired-cell attenuation; no new native event."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from ..y382.receipts import unpack,validate_rows,validate_experiment
MODES=('stock','keyed','shuffled','zero')
STATES=('initial_unshifted','trained_calibrated')
def unit(x):
    x=np.asarray(x,float);n=np.linalg.norm(x)
    return x/n if n>1e-12 else None
def cent(x,act):
    z=np.zeros_like(x,dtype=float)
    for i in act:z[i]=x[i]-np.mean(x[i])
    return z.reshape(-1)
def distance(x,y):
    a=unit(x);b=unit(y);return None if a is None or b is None else float(np.linalg.norm(a-b))
def lanes(z):
    x={k:unpack(v).astype(float) for k,v in z['lanes'].items()}
    act=np.zeros((2,128),bool);act[z['active']]=True
    x['active']=act;x['eligible']=(x['refractory']<=0)&act;x['margin']=x['voltage']-x['threshold'];x['supra']=(x['margin']>0)&act
    x['ideal']=x['supra']&x['eligible'];x['mesh']=unpack(z['raw'])*(unpack(z['sources'])>=0)
    return x
def evaluate(raw,sha):
    if not __debug__:raise RuntimeError('Y383 archive assertions required')
    if type(raw) is not bytes or hashlib.sha256(raw).hexdigest()!=sha:raise ValueError('external Y382 raw pin mismatch')
    d=json.loads(raw);c=d['capture'];m=c['manifest'];ar=c['arms']['factor'];groups=validate_experiment(c)
    out={}
    for ss in STATES:
        vals={k:[] for k in ('basal','voltage','margin','spike','mesh','threshold','eligible','basal_delta_rms','voltage_delta_rms','margin_delta_rms','margin_abs','drive_margin_rank')};counts={k:0 for k in ('paired_ticks','common_active_cells','common_eligible_cells','common_supra_eligible','common_sub_eligible','opposite_sign_eligible','spike_diff_common_eligible','refractory_only_difference','comparator_latch_mismatch','selected_cells','selected_eligible','selected_both_supra','selected_opposite_sign','budget_locked_cells','zero_current_event_ticks')}
        first_counts={k:0 for k in ('paired','both_eligible_cells','both_supra','both_sub','sign_cross','spike_diff','full_or_empty_budget_zones','active_zones')}
        for s in ar['probe_subjects']:
            for ctx in ('A','D','E'):
                rr={k:groups[ss,s,ctx,k] for k in MODES}
                for r in rr.values():validate_rows(r,full=True)
                dk=rr['keyed']['drive'];ds=rr['shuffled']['drive'];aidx=rr['keyed']['first'];bidx=rr['shuffled']['first']
                assert len(rr['keyed']['rows'])==len(rr['shuffled']['rows'])==8
                for i,(az,bz,zz) in enumerate(zip(rr['keyed']['rows'],rr['shuffled']['rows'],rr['zero']['rows'],strict=True)):
                    a=lanes(az);b=lanes(bz);ac=a['active']&b['active'];el=a['eligible']&b['eligible'];sp=(a['spikes']!=b['spikes'])&ac;sc=(a['supra']!=b['supra'])&el
                    counts['paired_ticks']+=1;counts['common_active_cells']+=int(ac.sum());counts['common_eligible_cells']+=int(el.sum());counts['common_supra_eligible']+=int((a['supra']&b['supra']&el).sum());counts['common_sub_eligible']+=int((~a['supra']&~b['supra']&el).sum());counts['opposite_sign_eligible']+=int(sc.sum());counts['spike_diff_common_eligible']+=int((sp&el).sum());counts['refractory_only_difference']+=int((sp&~el).sum());counts['comparator_latch_mismatch']+=int(np.sum((a['spikes']!=a['ideal'])&a['active'])+np.sum((b['spikes']!=b['ideal'])&b['active']));counts['zero_current_event_ticks']+=int(zz['current_events']>0)
                    sel=np.zeros((2,128),bool)
                    for z,(u,v) in enumerate(zip(dk,ds)):
                        sel[z,list(set(u)^set(v))]=True
                    counts['selected_cells']+=int((sel&ac).sum());counts['selected_eligible']+=int((sel&el).sum());counts['selected_both_supra']+=int((sel&el&a['supra']&b['supra']).sum());counts['selected_opposite_sign']+=int((sel&sc).sum())
                    for z in range(2):
                        if not ac[z].any():continue
                        for q in (a,b):
                            n=int(q['eligible'][z].sum());k=int((q['spikes'][z]>0).sum())
                            if k==0 or k==n:counts['budget_locked_cells']+=n
                    if el.any():
                        for k in ('basal','voltage','margin'):vals[k+'_delta_rms'].append(float(np.sqrt(np.mean((a[k][el]-b[k][el])**2))))
                        vals['margin_abs'].append(float(np.mean(abs(a['margin'][el]))))
                    if i==aidx==bidx:
                        first_counts['paired']+=1;first_counts['both_eligible_cells']+=int(el.sum());first_counts['both_supra']+=int((a['supra']&b['supra']&el).sum());first_counts['both_sub']+=int((~a['supra']&~b['supra']&el).sum());first_counts['sign_cross']+=int(sc.sum());first_counts['spike_diff']+=int(sp.sum())
                        for z in range(2):
                            if ac[z].any():
                                first_counts['active_zones']+=1;n=int(a['eligible'][z].sum());k=int((a['spikes'][z]>0).sum());first_counts['full_or_empty_budget_zones']+=int(k==0 or k==n)
                        zones=np.where(ac[:,0])[0]
                        for k in ('basal','voltage','threshold','margin'):
                            v=distance(cent(a[k],zones),cent(b[k],zones))
                            if v is not None:vals[k].append(v)
                        for k,ka in [('spike','spikes'),('mesh','mesh'),('eligible','eligible')]:
                            v=distance(np.asarray(a[ka],float).reshape(-1),np.asarray(b[ka],float).reshape(-1))
                            if v is not None:vals[k].append(v)
        assert counts['common_eligible_cells']==counts['common_supra_eligible']+counts['common_sub_eligible']+counts['opposite_sign_eligible']
        out[ss]={'counts':counts,'first':first_counts,'averages':{k:None if not v else float(np.mean(v)) for k,v in vals.items()},'samples':{k:len(v) for k,v in vals.items()}}
    return dict(seed=m['seed'],raw_sha256=sha,paired_queries=24,paired_ticks=192,source='Y382 exact archived native',new_physical_ticks=0,states=out)
def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    rows=json.loads(a.manifest.read_text());man={x['seed']:x for x in rows}
    if len(man)!=len(rows):raise ValueError('duplicate archived owner')
    result=[]
    for f in a.paths:
        seed=int(f.stem[4:]);m=man[seed]
        if f.stat().st_size!=m['local_raw_bytes']:raise ValueError('external Y382 raw size mismatch')
        v=evaluate(f.read_bytes(),m['local_raw_sha256'])
        if v['seed']!=seed:raise ValueError('archived owner mismatch')
        result.append(v)
    a.out.write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
