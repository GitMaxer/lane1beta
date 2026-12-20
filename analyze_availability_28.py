"""Historical fit/calibration, untouched new seeds test; selective reliability only."""
import hashlib,json
from pathlib import Path
import numpy as np
import torch
from analyze_order_25 import head,predict
from analyze_sleep_10 import phases
from ziwago.scco.state_retention import RecencyBank
from ziwago.scco.functional_availability import NAMES,evidence,fit,calibrate_threshold,admit
ROOT=Path(__file__).resolve().parent
FIT_SEEDS=(6607,6701,6803); CAL_SEEDS=(7207,7307); TEST_SEEDS=(7403,7507)

def load(seed,kind):
    prefix={'fit':'context27','cal':'rolling27','test':'availability28'}[kind]
    with np.load(ROOT/'results'/f'{prefix}_{seed}.npz',allow_pickle=False) as z:d={k:z[k] for k in z.files}
    s=d['spikes'].reshape(len(d['ticks']),-1);t=d['ticks'];rec=d['records'];ch=d['zone_state'];y=d['labels'];st=d['stages'];p=phases(t,json.loads(d['transitions'].item()));awake=np.array([np.all(p[b:e]=='awake') for b,e in rec]);assert np.array_equal(awake,d['awake']) and np.all(np.diff(t)==1)
    bank=RecencyBank(192,start_tick=int(t[0]),bands=(12,36,96));f=np.stack([bank.step(int(k),x) for k,x in zip(t,s)])
    idx=np.arange(len(t))[:,None];last=np.maximum.accumulate(np.where(s,idx,-1),axis=0);age=idx-last
    oracle=np.stack([(last>=0)&(age>=lo)&(age<hi) for lo,hi in ((0,12),(12,36),(36,96))],axis=1).astype(np.uint8);assert np.array_equal(f,oracle)
    feat=f[rec[:,1]-1];h=head(feat.reshape(len(y),-1),y,0,32);prob=predict(feat.reshape(len(y),-1),h).softmax(1).numpy();rel=ch[:,:,0]/(1+(ch[:,:,1]/.35)**2)
    rows=[]
    for i in np.flatnonzero(np.char.startswith(st,'held')):
        b,e=rec[i];ev=evidence(prob[i],rel[e-1],s[b:e],feat[i],feat[:32]);rows.append(dict(seed=seed,id=int(d['ids'][i]),tick=int(t[e-1]),awake=bool(awake[i]),evidence=ev.tolist(),prediction=int(prob[i].argmax()),target=int(y[i]),correct=bool(prob[i].argmax()==y[i]),stage=str(st[i])))
    return rows,len(t),hashlib.sha256(f.tobytes()).hexdigest()

def arrays(rows):return np.array([r['evidence'] for r in rows]),np.array([r['correct'] for r in rows]),np.array([r['awake'] for r in rows])

def stats(y,mask):
    n=int(mask.sum());c=int(y[mask].sum());return dict(accepted=n,correct=c,errors=n-c,coverage=n/len(y),accuracy=c/n if n else None,unanswered=len(y)-n,correct_per_all=c/len(y))

def auc(y,s):
    a=s[y];b=s[~y]
    return float(((a[:,None]>b).sum()+.5*(a[:,None]==b).sum())/(len(a)*len(b))) if len(a) and len(b) else None

def assess(train,cal,test):
    x,y,a=arrays(train);cx,cy,ca=arrays(cal);tx,ty,ta=arrays(test);model=fit(x[a],y[a]);base=fit(x[a],y[a],columns=(0,));phys=fit(x[a],y[a],columns=(1,2,3,4));
    controls={'confidence':lambda v:v[:,0],'chemistry':lambda v:v[:,1],'fitted_confidence':base.confidence,'telemetry_only':phys.confidence,'combined':model.confidence}
    result={'fit_awake':int(a.sum()),'cal_awake':int(ca.sum()),'test_awake':int(ta.sum()),'fit_n':len(y),'cal_n':len(cy),'test_n':len(ty),'baseline_all':stats(ty,np.ones(len(ty),bool)),'phase_only':stats(ty,ta),'methods':{},'combined_weights':dict(zip(NAMES+('bias',),model.weights.tolist())),'model_bytes':model.payload_bytes}
    for k,fn in controls.items():
        c=fn(cx);s=fn(tx);threshold=calibrate_threshold(c,ca,.75);mask=admit(s,ta,threshold)
        # Matched-count retrospective ranking: uses test scores, never labels, not an online policy.
        avail=np.flatnonzero(ta);order=avail[np.argsort(-s[avail],kind='stable')];m=np.zeros(len(ty),bool);m[order[:int(np.ceil(.75*len(avail)))]]=True
        result['methods'][k]=dict(threshold=threshold,calibration=stats(cy,admit(c,ca,threshold)),test=stats(ty,mask),matched_count=stats(ty,m),awake_auc=auc(ty[ta],s[ta]),test_scores=s.tolist(),accepted_mask=mask.tolist(),by_seed={str(seed):stats(ty[sel],mask[sel]) for seed in sorted(set(r['seed'] for r in test)) for sel in [np.array([r['seed']==seed for r in test])]})
    return result

def controlled():
    # Synthetic availability regimes, not physiology. Confidence is deliberately
    # overconfident in novel cases, whereas old outcomes reveal the association.
    def make(seed,n):
        rng=np.random.default_rng(seed);rows=[]
        for _ in range(n):
            mode=int(rng.integers(3));confidence=float(rng.uniform(.65,.98));release=float(rng.uniform(.3,.9));activity=float(rng.uniform(.1,.3));novelty=float(rng.uniform(.05,.3));recent=float(rng.uniform(.1,.4))
            if mode==1:activity*=.03;recent*=.03
            if mode==2:novelty=float(rng.uniform(.8,1))
            correct=bool(rng.random()<(.97 if mode==0 else .13));rows.append(dict(seed=seed,awake=True,correct=correct,evidence=[confidence,release,activity,novelty,recent],regime=mode))
        return rows
    return assess(make(7603,180),make(7703,120),make(7807,120))

if __name__=='__main__':
    torch.set_num_threads(1);groups={};meta={}
    for kind,seeds in [('fit',FIT_SEEDS),('cal',CAL_SEEDS),('test',TEST_SEEDS)]:
        groups[kind]=[]
        for seed in seeds:
            r,n,digest=load(seed,kind);groups[kind].extend(r);meta[str(seed)]=dict(ticks=n,oracle_digest=digest,partition=kind)
    out=dict(physical=assess(groups['fit'],groups['cal'],groups['test']),controlled=controlled(),trajectories=meta,rows=groups)
    path=ROOT/'results'/'availability_28.json';import sys
    if '--verify' in sys.argv:assert json.loads(json.dumps(out,allow_nan=False))==json.loads(path.read_text());print('exact repeat')
    else:path.write_text(json.dumps(out,indent=2,allow_nan=False))
    for k in ('physical','controlled'):
        r=out[k];print(k,'baseline',r['phase_only']);print({m:(x['test'],x['matched_count'],x['awake_auc']) for m,x in r['methods'].items()})
