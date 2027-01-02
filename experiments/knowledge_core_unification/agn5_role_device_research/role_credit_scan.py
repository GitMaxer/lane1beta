"""Observe count-neutral actual native causal changes, learn only from those
receipts, protect A features under B acquisition, verify held actual Flat.
All maps transient, no release of weights or raw traces, native defaults frozen.
"""
from __future__ import annotations
import argparse,json,tempfile
from pathlib import Path
import numpy as np
import torch
from source_panel import ExpandedSource,FIT
from scaled_owner import scaled_owner
from phase_scan import _actual_tick,_checkpoint,_native_sha,CONTACT_BUDGET,DOSE_FRACTION,flatten,phase_digest
from observe_pre import observe_pre
from mesh_replay import MeshTyped
from observed_role_credit import CreditAdapter,learn,permute_update
from contact_scan import pair_stats
from expanded_scan import check_pair
TRAIN_PHASE=(1,3,7,22,34,89);TEST_PHASE=(1,7,22,34,144,200)
A=((0,1,2),(1,0,2),(0,1,3),(1,0,3));B=((4,5,6),(5,4,6),(4,5,7),(5,4,7));OLD=((0,1,2),(1,0,2),(0,1,3),(1,0,3));CAL=((8,9,10),(9,8,10),(12,13,14),(13,12,14));HELD=((16,17,18),(17,16,18),(20,21,22),(21,20,22))

def fork(q,src,k,seed,anchor,w,maps=None,sham=False):
 kw=dict(mode='typed',seed=seed+2000,contact_budget=CONTACT_BUDGET,fraction=DOSE_FRACTION)
 a=MeshTyped(q,**kw) if maps is None else CreditAdapter(q,**kw,maps=maps,sham=sham)
 with q.evaluation_context(strict_content=True):
    with observe_pre(q) as (diag,prior):
        if maps is not None:a.prior=prior
        rows=[_actual_tick(q,src,k,'typed',a,learn=False)]
 if phase_digest(q)!=anchor or _native_sha(q)!=w:raise RuntimeError('physical rollback drift')
 if maps is not None:
    for key,(e,m) in a.predictions.items():
        if not np.array_equal(e.reshape(diag[key]['emitted'].shape),diag[key]['emitted']!=0):raise RuntimeError('event prediction mismatch')
 return dict(rows=rows,diag=flatten(diag,rows),mesh=a.mesh),getattr(a,'credit',None)

def collect(q,src,seed,w,maps,keys,quick):
 initial=_checkpoint(q);history=ticks=0;rows={i:[] for i in range(len(maps))};summary=[];features={i:[] for i in range(len(maps))}
 with q.evaluation_context(strict_content=True):
    for ph in TRAIN_PHASE[:1] if quick else TRAIN_PHASE:
        while history<ph:_actual_tick(q,src,FIT[history%len(FIT)],'stock');history+=1;ticks+=1
        anchor=phase_digest(q);nr=0
        for k in keys:
            a,f=fork(q,src,k,seed,anchor,w,maps);b,_=fork(q,src,k,seed,anchor,w);s,_=fork(q,src,k,seed,anchor,w,maps,True);ticks+=3;check_pair({'a':a,'s':s},'a','s')
            for z,(feat,d) in f.items():
                x=next(v for key,v in a['diag'].items() if key[1]==z)['emitted'].reshape(-1);y=next(v for key,v in b['diag'].items() if key[1]==z)['emitted'].reshape(-1);sh=next(v for key,v in s['diag'].items() if key[1]==z)['emitted'].reshape(-1);e=x-y;es=sh-y;features[z].append(feat)
                # Causal evidence must outperform the equally bounded random
                # control in signed physical effect. Not an output label.
                if abs(e.sum())<1e-10 and d@e>d@es+1e-10 and np.count_nonzero(e):rows[z].append((feat,e,d));nr+=1
        summary.append(dict(phase=ph,qualified=nr));print('credit collect',seed,ph,nr,flush=True)
 if _checkpoint(q)!=initial:raise RuntimeError('collect rollback')
 return rows,features,ticks,summary

def eval_panel(q,src,seed,w,maps,keys,cohort,quick):
 initial=_checkpoint(q);history=ticks=0;out=[]
 with q.evaluation_context(strict_content=True):
    for ph in TEST_PHASE[:1] if quick else TEST_PHASE:
        while history<ph:_actual_tick(q,src,FIT[history%len(FIT)],'stock');history+=1;ticks+=1
        anchor=phase_digest(q);pairs=[];ret=[]
        for i in (0,2):
            a={m:fork(q,src,keys[i],seed,anchor,w,v)[0] for m,v in maps.items()};b={m:fork(q,src,keys[i+1],seed,anchor,w,v)[0] for m,v in maps.items()};ticks+=2*len(maps)
            pairs.append(dict(pair=[i,i+1],arms={m:pair_stats(a[m],b[m])[0] for m in maps}))
            for k,case in [(i,a),(i+1,b)]:
                aa=case['afterA'];bb=case['afterB'];uu=case['unprotected'];ss=case['permuted'];
                def hd(x,y):return int(np.count_nonzero(np.asarray(x['rows'][0]['spikes'])!=np.asarray(y['rows'][0]['spikes'])))
                ret.append(dict(key=k,A_B_spike_hamming=hd(aa,bb),A_unprotected_hamming=hd(aa,uu),A_permuted_hamming=hd(aa,ss),A_B_mesh_exact=bool(np.array_equal(aa['mesh']['activity'],bb['mesh']['activity']))))
        print('credit eval',seed,cohort,ph,[(m,sum(x['arms'][m]['bits']>0 for x in pairs)) for m in maps],flush=True);out.append(dict(phase=ph,pairs=pairs,retention=ret))
 if _checkpoint(q)!=initial:raise RuntimeError('panel rollback')
 return dict(cohort=cohort,ticks=ticks,phases=out)

def run(seed,root,columns,neurons,device,quick=False):
 q=scaled_owner(seed,root,columns=columns,neurons=neurons,stochastic=False);q.to(device);dev=str(q.moe_cortex.columns[0].pyr.v_s.device);src=ExpandedSource(q,seed);initial=_checkpoint(q);w=_native_sha(q);zero=[np.zeros((neurons,71)) for _ in range(columns)]
 try:
    a,af,at,ars=collect(q,src,seed,w,zero,A,quick);ma=[];report=[]
    for z in range(columns):m,r=learn(a[z],neurons);ma.append(m);report.append(dict(zone=z,A=r))
    b,bf,bt,brs=collect(q,src,seed,w,ma,B,quick);mb=[];mu=[];ms=[]
    for z in range(columns):
        m,r=learn(b[z],neurons,old=ma[z],protect=af[z]);u,ur=learn(b[z],neurons,old=ma[z]);dur=u-ma[z];delta=m-ma[z];dur*=min(1.,np.linalg.norm(delta)/max(1e-30,np.linalg.norm(dur)));u=ma[z]+dur;s=permute_update(ma[z],delta,seed+30000+z);mb.append(m);mu.append(u);ms.append(s);report[z].update(B=r,B_unprotected=ur,matched_B_norm=float(np.linalg.norm(delta)),unprotected_norm=float(np.linalg.norm(dur)),permuted_norm=float(np.linalg.norm(s-ma[z])))
    maps=dict(fixed=zero,afterA=ma,afterB=mb,unprotected=mu,permuted=ms);panels=[eval_panel(q,src,seed,w,maps,k,c,quick) for c,k in [('OLD_A',OLD),('CAL',CAL),('HELD',HELD)]]
    if _checkpoint(q)!=initial or _native_sha(q)!=w:raise RuntimeError('full state rollback')
    return dict(seed=seed,actual_ticks=at+bt+sum(x['ticks'] for x in panels),columns=columns,neurons=neurons,device=dev,source_sha=src.table_sha,cue_sha=src.cue_sha,weight_sha=w,source_view='role_0_1_3',collect_A=ars,collect_B=brs,learn=report,panels=panels)
 finally:q.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--columns',type=int,default=2);p.add_argument('--neurons',type=int,default=32);p.add_argument('--device',default='cpu');p.add_argument('--quick',action='store_true');p.add_argument('--output',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1)
 with tempfile.TemporaryDirectory() as t:r=run(a.seed,Path(t),a.columns,a.neurons,a.device,a.quick);a.output.write_text(json.dumps(r,allow_nan=False,indent=2,default=lambda v:v.item() if isinstance(v,np.generic) else (_ for _ in ()).throw(TypeError(type(v).__name__))))
