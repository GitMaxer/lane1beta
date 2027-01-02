"""Matched-width acceleration-only topology and strong Euclidean controls."""
import time
import numpy as np
from .local_persistent_topology import persistent_h0_h1,signature,sample_raw,sample_delay

GEOMETRY_MODES=('persistent_raw','persistent_delay_fixed','persistent_delay_adaptive')
CONTROL_MODES=('fourier','covariance_moments','euclidean_delay')
MODES=GEOMETRY_MODES+CONTROL_MODES
WIDTHS=(24,48)
FS=50.


def _corr(a,lag):
    if not 1<=lag<len(a)-1:return 0.
    x=a[:-lag];y=a[lag:];den=np.linalg.norm(x)*np.linalg.norm(y);return float(np.clip(np.dot(x,y)/den,-1.,1.)) if den>1e-14 else 0.


def _spectral(m):
    a=m-m.mean();f=np.fft.rfftfreq(len(a),d=1/FS);p=np.abs(np.fft.rfft(a*np.hanning(len(a))))**2;p[0]=0.;s=p.sum();q=p/s if s>1e-20 else np.zeros_like(p)
    valid=np.flatnonzero((f>=.4-1e-12)&(f<=8.))
    ranked=valid[np.argsort(-q[valid],kind='stable')] if len(valid) else np.array([],dtype=int);peak=int(ranked[0]) if len(ranked) and q[ranked[0]]>0 else 0;second=int(ranked[1]) if len(ranked)>1 and peak>0 else 0
    freq=float(f[peak]);period=int(round(FS/freq)) if freq>0 else 0;lag=int(np.clip(round(FS/(4*freq)),3,25)) if freq>0 else 10
    pos=q[q>0];ent=float(-np.sum(pos*np.log(pos))/np.log(max(len(q)-1,2))) if len(pos) else 0.
    band=lambda lo,hi:float(q[(f>=lo)&(f<hi)].sum());med=float(f[min(int(np.searchsorted(np.cumsum(q),.5)),len(f)-1)]) if s>1e-20 else 0.
    base=np.array([freq,ent,q[peak],band(.4,1.5),band(1.5,3.),band(3.,6.)]);extra=np.array([f[second],q[second],np.sum(f*q),med,band(6.,12.),_corr(a,period),_corr(a,10),max([0.]+[_corr(a,l) for l in range(12,51)])]);return {6:base,14:np.r_[base,extra]},lag


def _moments(x,m):
    c=x-x.mean(0);z=m-m.mean();std=float(z.std());cov=c.T@c/len(c);eig=np.maximum(np.linalg.eigvalsh(cov),0.);eig=eig/max(eig.sum(),1e-12);v=z/max(std,1e-12);der=np.diff(x,axis=0);energy=np.sqrt(np.mean(np.sum(c*c,axis=1)));d=float(np.sqrt(np.mean(np.sum(der*der,axis=1)))/max(energy,1e-12));base=np.r_[eig,np.mean(v**3),np.mean(v**4)-3 if std>1e-12 else 0.,d];extra=np.r_[np.quantile(v,[.1,.5,.9]),np.ptp(v),[_corr(z,l) for l in (1,10,25,50)]];return {6:base,14:np.r_[base,extra]}


def _euclidean(cloud):
    dist=np.linalg.norm(cloud[:,None,:]-cloud[None,:,:],axis=2);vals=dist[np.triu_indices(len(cloud),1)];base=np.r_[np.quantile(vals,[.1,.25,.5,.75,.9]),vals.max()];e=np.maximum(np.linalg.eigvalsh(cloud.T@cloud/len(cloud)),0.);e=e/max(e.sum(),1e-12);np.fill_diagonal(dist,np.inf);nn=dist.min(1);extra=np.r_[e,vals.mean(),vals.std(),nn.mean(),nn.max(),np.linalg.norm(cloud,axis=1).max()];return {6:base,14:np.r_[base,extra]}


def extract_window(acceleration):
    a=np.asarray(acceleration,dtype=np.float64)
    if a.ndim!=3 or a.shape[1:]!=(3,3) or len(a) not in (125,250) or not np.isfinite(a).all() or np.max(np.abs(a))>1e5:raise ValueError('invalid acceleration-only source window')
    common=[];outs={m:{6:[],14:[]} for m in MODES};times={m:0. for m in MODES};work={m:[] for m in GEOMETRY_MODES}
    for sensor in range(3):
        x=a[:,sensor,:];m=np.linalg.norm(x,axis=1);c=x-x.mean(0);common.extend([m.mean(),np.sqrt(np.mean(np.sum(c*c,axis=1)))])
        t=time.perf_counter_ns();spec,lag=_spectral(m);times['fourier']+=(time.perf_counter_ns()-t)/1e6
        t=time.perf_counter_ns();mom=_moments(x,m);times['covariance_moments']+=(time.perf_counter_ns()-t)/1e6
        t=time.perf_counter_ns();raw=sample_raw(x);raw_ms=(time.perf_counter_ns()-t)/1e6;t=time.perf_counter_ns();fixed=sample_delay(m,10);fixed_ms=(time.perf_counter_ns()-t)/1e6;t=time.perf_counter_ns();adapt=sample_delay(m,lag);adapt_ms=(time.perf_counter_ns()-t)/1e6
        t=time.perf_counter_ns();eu=_euclidean(adapt);times['euclidean_delay']+=(time.perf_counter_ns()-t)/1e6+adapt_ms
        for name,features in (('fourier',spec),('covariance_moments',mom),('euclidean_delay',eu)):
            for w in (6,14):outs[name][w].append(features[w])
        for name,cloud,setup in (('persistent_raw',raw,raw_ms),('persistent_delay_fixed',fixed,fixed_ms),('persistent_delay_adaptive',adapt,adapt_ms)):
            t=time.perf_counter_ns();p=persistent_h0_h1(cloud);ph_ms=(time.perf_counter_ns()-t)/1e6;t=time.perf_counter_ns()
            for w in (6,14):outs[name][w].append(signature(p,w))
            times[name]+=(time.perf_counter_ns()-t)/1e6+ph_ms+setup;work[name].append(dict(points=p.points,edges=p.edges,triangles=p.triangles,xor_reductions=p.xor_reductions,pivot_columns=p.pivot_columns,numeric_workspace_bytes=p.numeric_workspace_bytes,logical_pivot_payload_bytes=p.logical_pivot_payload_bytes,ph_ms=ph_ms))
    # Include adaptive lag selection computation in both adaptive topology and
    # matched delay-cloud control. No hidden spectral preprocessing cost.
    times['persistent_delay_adaptive']+=times['fourier'];times['euclidean_delay']+=times['fourier']
    features={name:{6+3*w:np.concatenate([np.asarray(common),*outs[name][w]]) for w in (6,14)} for name in MODES}
    if any(v.shape!=(width,) or not np.isfinite(v).all() for m in features.values() for width,v in m.items()):raise AssertionError('invalid matched feature shape/value')
    return features,times,work


def future_recurrence(future):
    a=np.asarray(future,dtype=np.float64)
    if a.shape!=(125,3,3) or not np.isfinite(a).all():raise ValueError('future-only acceleration target required')
    out=[]
    for k in range(3):
        m=np.linalg.norm(a[:,k,:],axis=1);z=m-m.mean();out.append(0. if z.std()<.05 else max([0.]+[_corr(z,l) for l in range(12,51)]))
    return np.asarray(out)
