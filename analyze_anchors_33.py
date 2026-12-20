"""I-33: fixed-head causal feature interventions and frozen graph recompilation.
Selection: grow 20, fit 20, validation 8, test 24; no test outcomes in search.
Two novel physical seeds and three explicitly historical paired trajectories.
"""
from pathlib import Path
import json
from dataclasses import asdict
import numpy as np
import torch
from analyze_order_25 import head,predict,order_stream
from ziwago.scco.state_retention import RecencyBank
from ziwago.scco.structural_anchors import select_anchors,mask_pairs,losses,deformation,compact_order_stream
from replay_integration_06 import act
ROOT=Path(__file__).resolve().parent
GROW,FIT,VAL=20,20,8
END=GROW+FIT+VAL
SEEDS=(5407,5501,5603,9701,9803)


def report(x,y,h):
    p=predict(x,h).numpy();l,c=losses(p,y)
    return dict(correct=int(c.sum()),n=len(y),nll=float(l.mean())),c


def evaluate_seed(seed):
    states={};prefix=None;plan={};out={};frames=0
    for mode in ('immediate','sleep'):
        with np.load(ROOT/'results'/f'order25_{seed}_{mode}.npz',allow_pickle=False) as d:
            sp,ch,t,rec,y,awake=[d[k] for k in ('spikes','zone_state','ticks','records','labels','awake')]
        freeze=int(rec[GROW-1,1]);boundary=int(rec[END-1,1]);s=sp.reshape(len(sp),-1);r=np.stack([act(ti,zi).release for ti,zi in zip(t,ch)]).repeat(64,axis=1)**.25
        assert awake[END:].all()
        if prefix is None:prefix=(sp[:boundary].copy(),ch[:boundary].copy(),y.copy())
        else:assert all(np.array_equal(a,b) for a,b in zip(prefix,(sp[:boundary],ch[:boundary],y)))
        a,g,_,_=order_stream(s,r,t,freeze);n=len(g);a=a[:,:2*n];end=rec[:,1]-1
        m=RecencyBank(s.shape[1],start_tick=int(t[0]),bands=(12,36,96));rb=np.stack([m.step(int(ti),x) for ti,x in zip(t,s)])[end].reshape(len(end),-1)
        z=a[end];res={};full_ids=tuple(range(n))
        for name,base in [('relations',np.empty((len(y),0),np.uint8)),('combined',rb)]:
            x=np.c_[base,z];bw=base.shape[1]
            if mode=='immediate':
                h=head(x,y,GROW,GROW+FIT)
                q=select_anchors(x[GROW+FIT:END],y[GROW+FIT:END],bw,lambda v:predict(v,h).numpy(),max_evaluations=64,tolerance=.01)
                # Same number of retained pairs as FEC, activity ranking on fit only.
                count=z[GROW:GROW+FIT].reshape(FIT,n,2).sum((0,2));freq=tuple(sorted(sorted(range(n),key=lambda j:(-int(count[j]),j))[:len(q.keep)]));rand=tuple(sorted(np.random.default_rng(seed+33).choice(n,len(q.keep),replace=False).tolist())) if q.keep else ()
                plan[name]=(h,q,freq,rand,g)
            h,q,freq,rand,oldg=plan[name];assert oldg==g
            keep=q.keep;compiled,visits=compact_order_stream(s,r,t,g,keep);assert np.array_equal(compiled[freeze:],mask_pairs(a[freeze:],0,keep));frames+=len(s)-freeze
            v=x[END:];target=y[END:];full,bc=report(v,target,h);variants={'full':full};geom={};
            for k,ids in [('selected',keep),('frequency',freq),('random',rand),('none',())]:
                masked=mask_pairs(v,bw,ids);p,c=report(masked,target,h);p.update(spoiled=int((bc&~c).sum()),repaired=int((~bc&c).sum()));variants[k]=p;geom[k]=deformation(v,masked)
            # Recompiled graph output is equivalent to masking with unchanged decoder.
            assert np.array_equal(np.c_[base[END:],compiled[end[END:]]],mask_pairs(v,bw,keep))
            res[name]=dict(selection=asdict(q),graph=g,frequency=freq,random=rand,test=variants,psi=geom,pair_visits_full=len(s)*n,pair_visits_retained=visits,frame_checks=len(s)-freeze)
        out[mode]=dict(ticks=len(t),test_n=len(y)-END,awake=int(awake[END:].sum()),modes=res)
    return dict(seed=seed,historical=seed<9700,branches=out,frame_checks=frames)


def controlled(seed):
    rng=np.random.default_rng(seed);rows=[];rec=[];labels=[]
    for i in range(120):
        y=int(rng.integers(2));gap=int(rng.choice([2,10] if i<80 else [20,36,60]));x=np.zeros((gap+15,8),np.uint8);x[1,y]=1;x[1+gap,1-y]=1;x[-1,2]=1
        if rng.random()<.5:x[int(rng.integers(2,len(x)-1)),int(rng.integers(3,8))]=1
        b=len(rows);rows.extend(x);rec.append((b,len(rows)));labels.append(y)
    s=np.stack(rows);r=np.ones_like(s,float);t=np.arange(len(s));y=np.array(labels);rec=np.array(rec);freeze=int(rec[39,1]);a,g,_,_=order_stream(s,r,t,freeze);n=len(g);a=a[:,:2*n];z=a[rec[:,1]-1];h=head(z,y,40,65);q=select_anchors(z[65:80],y[65:80],0,lambda x:predict(x,h).numpy(),max_evaluations=64,tolerance=.01);comp,vis=compact_order_stream(s,r,t,g,q.keep);assert np.array_equal(comp[freeze:],mask_pairs(a[freeze:],0,q.keep));
    full,_=report(z[80:],y[80:],h);sel,_=report(comp[rec[80:,1]-1],y[80:],h);no,_=report(mask_pairs(z[80:],0,()),y[80:],h);return dict(seed=seed,graph=g,selection=asdict(q),full=full,selected=sel,none=no,psi=deformation(z[80:],comp[rec[80:,1]-1]),visits_full=len(s)*n,visits_retained=vis)


def run():
    torch.set_num_threads(1);c=[controlled(s) for s in (3301,3307,3313)];runs=[evaluate_seed(s) for s in SEEDS];return dict(controlled=c,runs=runs)
if __name__=='__main__':
    import sys
    d=run();p=ROOT/'results'/'anchors_33.json'
    if '--verify' in sys.argv:assert json.loads(json.dumps(d,allow_nan=False))==json.loads(p.read_text());print('exact repeat')
    else:p.write_text(json.dumps(d,indent=2,allow_nan=False))
    print('controlled',[(r['seed'],r['selection']['keep'],r['full'],r['selected']) for r in d['controlled']]);
    for r in d['runs']:
        print(r['seed'],[(b,k,v['selection']['keep'],v['test']) for b,t in r['branches'].items() for k,v in t['modes'].items()],flush=True)
