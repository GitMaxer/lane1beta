"""I-26: matched anchors, independent held-out set, frozen readouts.
All alignment fits exclude held-out rows. Paired alignment uses immediate-branch
anchor responses, not target labels; it is a counterfactual diagnostic.
"""
from capture_alignment_26 import SEEDS,ROOT,FIT,ANCHOR,TEST,np,torch,json
from analyze_order_25 import head,predict,score
from ziwago.scco.state_retention import RecencyBank
from ziwago.scco.state_compilation import select_sources
from ziwago.scco.representation_alignment import fit_alignment,functional_sources
from analyze_sleep_10 import phases
from itertools import product
import hashlib

BRANCHES=('immediate','sleep','quiet')
END=FIT+ANCHOR

def load(seed,mode):
    with np.load(ROOT/'results'/f'align26_{seed}_{mode}.npz',allow_pickle=False) as z:d={k:z[k] for k in z.files}
    s=d['spikes'];t=d['ticks'];rec=d['records'];assert s.shape[1:]==(3,64) and np.all(np.diff(t)==1) and len(rec)==FIT+TEST
    p=phases(t,json.loads(d['transitions'].item()));d['phase']=p
    bank=RecencyBank(192,start_tick=int(t[0]),bands=(12,36,96));r=np.stack([bank.step(int(k),x.ravel()) for k,x in zip(t,s)])
    # Independently calculate last timestamps, not the bank's internal state.
    idx=np.arange(len(t))[:,None];last=np.maximum.accumulate(np.where(s.reshape(len(t),-1),idx,-1),axis=0);age=idx-last
    oracle=np.stack([(last>=0)&(age>=lo)&(age<hi) for lo,hi in ((0,12),(12,36),(36,96))],axis=1).astype(np.uint8)
    assert np.array_equal(r,oracle)
    d['features']=r[rec[:,1]-1];d['prior']=np.stack([r[b-1] if b else np.zeros((3,192),np.uint8) for b in rec[:,0]])
    d['digest']=hashlib.sha256(r.tobytes()).hexdigest()
    return d

def normalized(x,h):
    mu,sd,w=h;return ((torch.tensor(x,dtype=torch.float32)-mu)/sd).clamp(-8,8).numpy()

def logits(z,h):
    z=torch.tensor(z,dtype=torch.float32).clamp(-8,8);return torch.cat((z,torch.ones(len(z),1)),1)@h[2]

def report(x,y,ref,reference_head,*,fit=FIT,anchors=ANCHOR):
    end=fit+anchors
    h=reference_head;z=normalized(x,h);zr=normalized(ref,h);a=z[fit:end];b=zr[fit:end];held=z[end:];refheld=zr[end:];yt=y[end:];o={}
    o['fixed']=score(logits(held,h),yt)
    # Only post-branch anchor labels are used only by the diagnostic new head.
    o['new_head']=score(predict(x,head(x,y,fit,end))[end:],yt)
    # An equal-size pre-branch reference controls training set size.
    o['fixed_equal_count']=score(predict(x,head(ref,y,fit-anchors,fit))[end:],yt)
    o['majority']=int((yt==np.bincount(y[fit:end],minlength=2).argmax()).sum())
    o['feature_mse_fixed']=float(np.mean((held-refheld)**2));o['maps']={}
    for mode in ('mean','moments','paired','paired_shuffled','prior_moments'):
        if mode=='paired_shuffled':m=fit_alignment(a,b[np.random.default_rng(99).permutation(len(b))],mode='paired')
        elif mode=='prior_moments':m=fit_alignment(a,zr[:fit],mode='moments')
        else:m=fit_alignment(a,b,mode=mode)
        zt=m.transform(held);o['maps'][mode]=dict(score=score(logits(zt,h),yt),feature_mse=float(np.mean((np.clip(zt,-8,8)-refheld)**2)),bytes=m.payload_bytes)
    return o

def analyze(seed):
    d={k:load(seed,k) for k in BRANCHES};ref=d['immediate'];y=ref['labels'];n=int(ref['records'][FIT-1,1]);r=ref['zone_state'][:n];release=r[:,:,0]/(1+(r[:,:,1]/.35)**2)
    for b in d.values():
        assert all(np.array_equal(ref[k][:n],b[k][:n]) for k in ('ticks','spikes','zone_state'))
        assert np.array_equal(y,b['labels']) and np.array_equal(ref['conditions'],b['conditions']) and np.array_equal(ref['features'][:FIT],b['features'][:FIT])
    ids={'all192':tuple(range(192)),'variance52':select_sources(ref['spikes'][:n],release,52,mode='variance').sources,'functional52':functional_sources(ref['features'][:FIT],y[:FIT],3,52)}
    o=dict(seed=seed,ids=ids,branches={},test_counts=np.bincount(y[END:],minlength=2).tolist(),anchor_counts=np.bincount(y[FIT:END],minlength=2).tolist())
    for k,b in d.items():
        out={};start=int(b['rest_end']);e=int(b['records'][END,0]);rel=b['zone_state'][:,:,0]/(1+(b['zone_state'][:,:,1]/.35)**2)
        for name,src in ids.items():
            x=b['features'][:,:,src].reshape(len(y),-1);xr=ref['features'][:,:,src].reshape(len(y),-1);h=head(xr,y,0,FIT)
            out[name]=report(x,y,xr,h)
        p=b['phase'];prior=b['prior'].reshape(len(y),-1);out['prior_control']=score(predict(prior,head(prior,y,FIT,END))[END:],y[END:]);o['branches'][k]=dict(scores=out,ticks=len(p),prefix=n,rest=start-n,rest_phases={v:int((p[n:start]==v).sum()) for v in ('awake','nrem','rem')},anchor_phases={v:int((p[start:e]==v).sum()) for v in ('awake','nrem','rem')},test_phases={v:int((p[e:]==v).sum()) for v in ('awake','nrem','rem')},release_before=float(rel[n-1].mean()),release_after=float(rel[start-1].mean()),test_events=int(b['spikes'][e:].sum()),digest=b['digest'])
        print(seed,k,{nm:{'fixed':a['fixed']['correct'],'new':a['new_head']['correct'],**{m:v['score']['correct'] for m,v in a['maps'].items()}} for nm,a in out.items() if nm!='prior_control'},flush=True)
    return o

if __name__=='__main__':
    torch.set_num_threads(1);runs=[analyze(seed) for seed in SEEDS];out=dict(runs=runs,fit=FIT,anchors=ANCHOR,test=TEST-ANCHOR,oracle_frames=sum(b['ticks'] for r in runs for b in r['branches'].values()),executed_host_ticks=sum(sum(b['ticks'] for b in r['branches'].values())-2*r['branches']['immediate']['prefix'] for r in runs))
    path=ROOT/'results'/'alignment_26.json'
    import sys
    if '--verify' in sys.argv:
        assert json.loads(json.dumps(out,allow_nan=False))==json.loads(path.read_text());print('exact repeat',flush=True)
    else:path.write_text(json.dumps(out,indent=2,allow_nan=False))
