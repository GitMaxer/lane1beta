"""Component-only selection by endogenous activity, no pair roles/labels.
FIT/CAL frozen before HELD. Maximal tonic reduction passing an event envelope.
This is not a native controller and not proof of semantic benefit.
"""
from pathlib import Path
import argparse,json,torch,numpy as np
from component_apical import observed,FIT,CAL,HELD
from tonic_operating_point import sim,panel
GRID=(0.,.25,.5,.625,.75,.875,.9375)

def envelope(a,ref,phase=False):
    s=a['spike'].sum(dim=(1,2));r=ref['spike'].sum(dim=(1,2));eligible=r>0
    # preserve within 10% of mean actual emitted activity, and 90% of
    # reference eventful sample windows (no correctness or labels).
    ratio=float(s.sum()/r.sum()) if r.sum()>0 else 0.
    retained=float((s[eligible]>0).float().mean()) if eligible.any() else 0.
    sr=a['spike'].sum(dim=(0,2));rr=ref['spike'].sum(dim=(0,2));phase_ok=bool(torch.where(rr>0,(sr>=.9*rr)&(sr<=1.1*rr),sr==0).all());return dict(ratio=ratio,eventful_retention=retained,phase_exact_envelope=phase_ok,passed=bool(.9<=ratio<=1.1 and retained>=.9 and (phase_ok or not phase)),reference_spikes=int(r.sum()),candidate_spikes=int(s.sum()),reference_eventful=int(eligible.sum()),phase_reference=rr.tolist(),phase_candidate=sr.tolist())

def choose(rows):
    qualified=[r['fraction'] for r in rows if r['fit']['passed'] and r['cal']['passed']]
    return max(qualified,default=0.)

def run(folder,seeds,phase=False):
    g=observed(folder);fit=np.concatenate([g[k] for k in FIT]);cal=np.concatenate([g[k] for k in CAL]);out=[]
    for seed in seeds:
        for tone in (1.5,4.):
            mb,b=sim(fit,seed,tone,0.,'stock',0);mc,c=sim(cal,seed,tone,0.,'stock',0);ticks=mb['component_sample_ticks']+mc['component_sample_ticks'];selection=[]
            for f in GRID:
                mf,x=sim(fit,seed,tone,f,'partial',0);mg,y=sim(cal,seed,tone,f,'partial',0);ticks+=mf['component_sample_ticks']+mg['component_sample_ticks'];selection.append(dict(fraction=f,fit=envelope(x,b,phase),cal=envelope(y,c,phase)))
            f=choose(selection);data={}
            for k in HELD:
                a=panel(g[k],seed,tone,f,0);b=panel(g[k],seed,tone,.875,0);ticks+=sum(q['component_sample_ticks'] for q in a.values())+sum(q['component_sample_ticks'] for q in b.values());data[str(k)]={'adaptive':a,'fixed':b}
            out.append(dict(seed=seed,tone=tone,selected=f,fit_cal=selection,held=data,ticks=ticks))
    return dict(records=out,phase_envelope=phase,grid=GRID,fit=FIT,cal=CAL,held=HELD,scope='actual components, observed prior source inputs, no actual Flat ticks; component tone challenge; no semantics')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('folder',type=Path);p.add_argument('--output',type=Path,required=True);p.add_argument('--seeds',type=int,nargs='+',default=[15811,15817,15823,15829]);p.add_argument('--phase',action='store_true');a=p.parse_args();torch.set_num_threads(1);a.output.write_text(json.dumps(run(a.folder,a.seeds,a.phase),indent=2,allow_nan=False))
