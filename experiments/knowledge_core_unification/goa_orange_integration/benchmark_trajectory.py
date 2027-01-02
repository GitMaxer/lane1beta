"""G15 bounded local order geometry: actual HKB fixture and actual HAPT.
Controlled loop order and real sensor transition retrieval, same feature
width/memory and participant-disjoint FIT/CAL/HELD; no native semantic claim.
"""
import argparse,json
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np
from ..orange_morphogenesis.hapt_observed_transitions import load,PHRASES
from ..goa_orange_reading.benchmark_hapt import calibrated_threshold,quality
from .path_signature import summarize
from .test_trajectory_atlas import time_world
from .trajectory_atlas import trajectory

PLANES=((0,1),(0,2),(1,2),(3,4),(3,5),(4,5))


def physical_descriptor(signal,scale,mode,rng):
    z=signal/scale
    common=np.r_[z[-1]-z[0],np.sum(np.linalg.norm(np.diff(z,axis=0),axis=1)),(len(z)-1)/50.]
    if mode=='signature' or mode=='shuffled_area':
        if mode=='shuffled_area':
            v=z.copy();v[1:-1]=v[1:-1][rng.permutation(len(v)-2)];z=v
        p=summarize(z,tuple(range(len(z))),PLANES);extra=p.area
    elif mode=='variation':extra=np.sum(np.abs(np.diff(z,axis=0)),axis=0)
    elif mode=='covariance':
        cov=np.cov(z.T);extra=[cov[i,j]for i,j in PLANES]
    else:raise ValueError(mode)
    return np.r_[common,extra]


def run(path):
    hkb=[]
    for seed in range(411,417):
        for reverse in (False,True):
            body,atlas,ref,steps,p=time_world(seed,reversed_order=reverse)
            before=body.dumps();start=perf_counter();r=trajectory(body,atlas,ref,steps,planes=((0,1),(2,3)));ms=(perf_counter()-start)*1000
            assert r.status=='candidate_only';assert before==body.dumps();assert np.allclose([q.coordinate for q in r.points],p,rtol=0,atol=2e-14)
            start=perf_counter();batch=trajectory(body,atlas,ref,steps,planes=((0,1),(2,3)),batch_authority=True);batch_ms=(perf_counter()-start)*1000
            assert batch.points==r.points and batch.signature==r.signature and before==body.dumps()
            assert (r.signature.area[0]<0)==reverse
            hkb.append(dict(seed=seed,reverse=reverse,area=r.signature.area,displacement=r.signature.displacement,length=r.signature.length,points=len(r.points),hkb_calls=r.hkb_calls,batched_hkb_calls=batch.hkb_calls,ms=ms,batched_ms=batch_ms,numeric_bytes=r.signature.numeric_nbytes))
    events,users=load(path);rows=[]
    for seed,unknown in zip((3119,3137,3163,3187,3203,3221),PHRASES):
        rng=np.random.default_rng(seed);u=rng.permutation(users);fit=[(i,k)for i in u[:12]for k in PHRASES if k!=unknown];cal=[(i,k)for i in u[12:19]for k in PHRASES];held=[(i,k)for i in u[19:]for k in PHRASES]
        # FIT-only physical scale; source groups are distinct participants.
        source=np.concatenate([events[i,k]['motion']for i,k in fit]);scale=np.maximum(source.std(0),1e-8)
        for mode in ('signature','variation','covariance','shuffled_area'):
            descriptor=lambda pairs:np.stack([physical_descriptor(events[i,k]['motion'],scale,mode,np.random.default_rng(seed*10000+int(i)*100+int(k)))for i,k in pairs])
            xf,xc,xh=map(descriptor,(fit,cal,held));mean=xf.mean(0);std=np.maximum(xf.std(0),1e-8);xf,xc,xh=[(x-mean)/std for x in (xf,xc,xh)]
            labels=np.array([k for i,k in fit]);choices=[]
            for ridge in (.05,.2,1.):
                cov=np.cov(xf.T)+ridge*np.eye(xf.shape[1]);eig,vec=np.linalg.eigh(cov);w=vec/np.sqrt(eig);bank=xf@w
                def pred(x,w=w,bank=bank,labels=labels,width=xf.shape[1]):
                    ds=np.sum(((x@w)[None,:]-bank)**2,axis=-1);j=int(np.argmin(ds));return float(np.exp(-ds[j]/(2.*width))),int(labels[j])
                obs=[pred(x)for x in xc];s,p=zip(*obs);t=calibrated_threshold(s,p,[k for i,k in cal],unknown);cq=quality([(i,k,v if a>=t else None)for (i,k),(a,v)in zip(cal,obs)],unknown);utility=.5*(cq['correct_known']/cq['known']+cq['refused_unknown']/cq['unknown']);choices.append((utility,ridge,t,pred,cq))
            util,ridge,threshold,predict,cq=max(choices,key=lambda a:(a[0],a[1]));tim=[];res=[];top=[]
            # Freeze selected numerical covariance and threshold before HELD.
            for p,x in zip(held,xh):
                start=perf_counter();s,k=predict(x);tim.append((perf_counter()-start)*1000);res.append((*p,k if s>=threshold else None));top.append((*p,k))
            rows.append(dict(seed=seed,unknown=unknown,mode=mode,fit_people=list(map(int,u[:12])),cal_people=list(map(int,u[12:19])),held_people=list(map(int,u[19:])),fit_rows=len(fit),numeric_feature_width=14,retained_feature_bytes=xf.nbytes,cal_choices=[dict(ridge=a[1],utility=a[0],threshold=a[2])for a in choices],chosen_ridge=ridge,threshold=threshold,held=quality(res,unknown),known_top1=quality(top,unknown)['correct_known'],median_query_score_ms=median(tim)))
    summary={}
    for mode in ('signature','variation','covariance','shuffled_area'):
        rr=[r for r in rows if r['mode']==mode];summary[mode]={k:sum(r['held'][k]for r in rr)for k in ('n','known','unknown','correct_known','wrong_known','refused_known','false_unknown','refused_unknown')};summary[mode]['known_top1']=sum(r['known_top1']for r in rr)
    return dict(caveat='Actual HKB API controlled ordered loops; actual HAPT physical transition motion descriptors, 29 participants reused across six disjoint split seeds, whole activity omitted. Each arm 14D and same FIT/CAL/HELD budget/nearest whitened Euclidean with same ridge search; shuffled area only preserves common endpoint/path-length/duration features as negative. No global trajectory uniqueness or native semantics. HKB times are explicit ticks, HAPT 50Hz duration is physical.',source='https://doi.org/10.24432/C54G7M',hkb=hkb,hkb_exact_points=sum(r['points']for r in hkb),hkb_order_correct=len(hkb),hkb_summary=dict(hkb_calls=sum(r['hkb_calls']for r in hkb),batch_calls=sum(r['batched_hkb_calls']for r in hkb),median_speed=median(r['ms']/r['batched_ms']for r in hkb)),summary=summary,rows=rows)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--hapt',type=Path,required=True);a=p.parse_args();print(json.dumps(run(a.hapt),indent=2))
