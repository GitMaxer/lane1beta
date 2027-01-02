"""Keep proposal event/margin matrices on the native torch device until the
chosen rows are known; transfer only K count/score summaries and selected
rows. CPU proposal construction remains identical to reference. Exact tie
resolution copies only near-max eligible rows. No native calls added.
"""
from __future__ import annotations
import time
import numpy as np
import torch
from blue_contact_native.upstream.native_adapter import array,digest
from causal_swap_search import events,deck,proposals,ANGLES,K
from factorized_prediction import Kernel
from contact_readout import centered_unit

def resident_fast(pre,g,source,seed,mode):
 if mode not in ('random','permuted'):raise ValueError('control mode')
 start=time.perf_counter_ns();kernel=Kernel(pre);x=array(g).reshape(-1).astype(float);src=centered_unit(source);z=torch.as_tensor(x[None,:],dtype=g.dtype,device=g.device)
 s0,m=events(kernel,z);_,jj=kernel.evaluate(z,derivative=True);s0=array(s0).reshape(-1).astype(bool);m=array(m).reshape(-1);jj=array(jj).reshape(-1);opened=array(pre.open_mask).reshape(-1).astype(bool)
 control=src[np.random.default_rng(seed+713).permutation(len(src))] if mode=='permuted' else src
 d1=deck(x,src,m,jj,opened,s0,seed,'direct');d2=deck(x,control,m,jj,opened,s0,seed+1,'direct' if mode=='permuted' else 'random');p1,v1,loc=proposals(x,d1);p2,v2,_=proposals(x,d2);n=len(p1)
 allp=torch.as_tensor(np.concatenate((p1,p2),0),dtype=g.dtype,device=g.device);ev,margin=events(kernel,allp);es=(ev[:n],ev[n:]);c0=int(s0.sum());s0dev=torch.as_tensor(s0,dtype=torch.float64,device=g.device);ds=(src,control);scores=[];counts=[];transferred=0;tie_rows=0
 # K scalars instead of dense K×N bool/margin transfers.
 for z in range(2):
    s=torch.as_tensor(ds[z],dtype=torch.float64,device=g.device);sc=(es[z].to(torch.float64)-s0dev)@s;co=es[z].sum(1);scores.append(array(sc));counts.append(array(co));transferred+=sc.numel()*sc.element_size()+co.numel()*co.element_size()
 v1 &= counts[0]==c0;v2 &= counts[1]==c0
 def pick(z,ii):
    nonlocal transferred,tie_rows
    val=scores[z];mx=float(max(val[i] for i in ii));near=[i for i in ii if mx-float(val[i])<=1e-12*max(1.,abs(mx))]
    if len(near)==1:
        i=near[0];return i,float(val[i])
    sub=array(es[z][near]);transferred+=sub.nbytes;tie_rows+=len(near);v=(sub.astype(float)-s0)@ds[z];j=max(range(len(near)),key=lambda t:(v[t],-near[t]));return near[j],float(v[j])
 best=(0,0,0.)
 for ai,a in enumerate(ANGLES):
    li=[i for i,(j,k) in enumerate(loc) if j==ai and v1[i]];ri=[i for i,(j,k) in enumerate(loc) if j==ai and v2[i]]
    if not li or not ri:continue
    # Strictly below positive admission threshold: no source score can win;
    # avoid GPU-to-host tie rows for uninformative zero-event proposals.
    if max(float(scores[0][i]) for i in li)<best[2]+1e-12-1e-14:continue
    l,sl=pick(0,li)
    if sl>best[2]+1e-12:
        r,sr=pick(1,ri);best=(l,r,float(sl))
 l,r,_=best;angle=0. if l==0 else ANGLES[loc[l][0]];receipts=[];ee=[];mm=[]
 for z,ix,p,valid in [(0,l,p1,v1),(1,r,p2,v2)]:
    e=array(es[z][ix]);m=array(margin[z*n+ix]);ee.append(e);mm.append(m);transferred+=e.nbytes+m.nbytes;score=float((e.astype(float)-s0)@ds[z]);v=p[ix].astype(float);sumerr=abs(v.sum()-x.sum());l2err=abs(np.linalg.norm(v)-np.linalg.norm(x))
    if sumerr>max(8e-6,2e-7*abs(x.sum())) or l2err>max(2e-6,2e-7*np.linalg.norm(x)):raise RuntimeError('conservation')
    receipts.append(dict(index=int(ix),angle=float(angle),score=score,base_count=c0,predicted_count=int(e.sum()),predicted_event_sha=digest(e),base_event_sha=digest(s0),predicted_bits=int(np.count_nonzero(e!=s0)),valid_proposals=int(valid.sum()),unique_proposals=len({digest(y) for y in p}),sum_error=float(sumerr),l2_error=float(l2err)))
 dense=ev.numel()*ev.element_size()+margin.numel()*margin.element_size()
 for r0 in receipts:r0.update(dense_event_margin_bytes=int(dense),resident_transferred_summary_bytes=int(transferred),tie_rows=int(tie_rows))
 return p1[l],p2[r],ee[0],ee[1],mm[0],mm[1],receipts,time.perf_counter_ns()-start

from screened_search import screen
def screened_resident(pre,g,source,seed,mode):
 start=time.perf_counter_ns();skip,e,m,reach,why=screen(pre,g)
 if not skip:
    a,b,ea,eb,ma,mb,rr,ns=resident_fast(pre,g,source,seed,mode)
    for r in rr:r.update(screen_skipped=False,screen_reason=why,screen_reach=reach)
    return a,b,ea,eb,ma,mb,rr,time.perf_counter_ns()-start
 x=array(g).reshape(-1).copy();count=int(e.sum());h=digest(e);r=dict(index=0,angle=0.,score=0.,base_count=count,predicted_count=count,predicted_event_sha=h,base_event_sha=h,predicted_bits=0,valid_proposals=None,unique_proposals=None,sum_error=0.,l2_error=0.,screen_skipped=True,screen_reason=why,screen_reach=reach,dense_event_margin_bytes=int(2*(1+len(ANGLES)*K)*len(x)*5),resident_transferred_summary_bytes=int(3*len(x)*5),tie_rows=0)
 return x,x.copy(),e,e.copy(),m,m.copy(),[r.copy(),r.copy()],time.perf_counter_ns()-start
