"""HMCE prospective detached native arithmetic experiment, not native acquisition.
Seed worlds frozen before execution. Native _update_projector exact CPU call on
small public synthetic matrices; no Flat, no source runtime mutation."""
import argparse, hashlib, json, math, sys
from pathlib import Path
import numpy as np
import torch
from ziwago.cortex.spiking_language import _update_projector
D,V,Q=96,7,128
EOS=6
SEEDS=(3109,3119,3121,3137)
ROUTES=('flat','factor','hybrid')
POLICIES=('stock','protect','sham')
MAX_BANK=64 # literal + teacher STOP per A key
TOL_ABS=2e-7
TOL_REL=3e-6
DOSE=.055
REPEATS_A=4
REPEATS_B=4
def unit(x):
    n=np.linalg.norm(x)
    if n<=1e-12 or not np.isfinite(n): raise ValueError('degenerate geometry')
    return x/n
def sha(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def margins(W,X,T):
    S=np.asarray(X,dtype=np.float64)@W.detach().numpy().astype(np.float64)
    old=S[np.arange(len(T)),T].copy()
    S[np.arange(len(T)),T]=-np.inf
    return old-S.max(1)
def source_hash(key,rev=1):
    return hashlib.sha256(json.dumps([key,rev],separators=(',',':')).encode()).hexdigest()
def world(seed,negative):
    rng=np.random.default_rng(seed)
    P=rng.standard_normal((D,Q),dtype=np.float32)/math.sqrt(D)
    # Fully observed source key = cue, role, context. Hidden response table
    # only in supervised teacher/evaluator. No target passed to feature().
    base=rng.integers(0,6,16); roles=rng.integers(0,6,2); ctx=rng.integers(0,6,2)
    if negative: Y=rng.integers(0,6,size=(16,2,2))
    else: Y=(base[:,None,None]+roles[None,:,None]+ctx[None,None,:])%6
    init=torch.from_numpy(rng.standard_normal((D,V),dtype=np.float32)*.012)
    drift=unit(rng.standard_normal(Q)).astype(np.float32)
    return rng,P,Y,init,drift
def feature(P,drift,key,wrapper,pos,prefix,route,shift=0):
    i,r,c=key
    if not (0<=i<16 and r in (0,1) and c in (0,1) and wrapper in range(8)
            and pos in (0,1) and ((pos==0 and prefix is None) or (pos==1 and prefix in range(V)))):
        raise ValueError('observation domain')
    # All route families same persistent P and D coordinates. Flat sensory bag
    # uses literal key parts, surface wrapper and committed output prefix.
    a=np.zeros(Q,np.float32);b=np.zeros_like(a)
    for k,v in ((i,1),(16+r,.7),(18+c,.7),(20+wrapper,.85),(28+pos,1),(31+(prefix or 0),.35 if pos else 0)):
        a[k]+=v
    # Factor treats observed roles and context as explicit typed site addresses,
    # retains conjunction identity and actual committed prefix. No label.
    for k,v in ((i,.75),(16+r,.45),(18+c,.45),(40+4*i+2*r+c,1.35),
                (20+wrapper,.25),(28+pos,1),(31+(prefix or 0),.35 if pos else 0)):
        b[k]+=v
    # Controlled nonsemantic sensory drift, shared actual observation in all arms.
    a+=shift*drift;b+=shift*drift
    if route=='flat': x=P@a
    elif route=='factor': x=P@b
    elif route=='hybrid': x=np.r_[P[:D//2]@a,P[D//2:]@b]
    else: raise ValueError('route')
    return np.ascontiguousarray(unit(x.astype(np.float64)).astype(np.float32))
def direction(x,W,bank,mode,seed,event):
    if mode=='stock' or not bank:return x.copy(),0,1.
    X=np.stack([q['x'] for q in bank]);T=np.array([q['target'] for q in bank])
    m=margins(W,X,T); good=m>1e-6
    if not good.any():return x.copy(),0,1.
    # Hard null feature retains all static old scores for CURRENTLY positive
    # old train rows. No already-wrong row protection, no heldout labels.
    _,s,v=np.linalg.svd(X[good].astype(np.float64),full_matrices=False)
    B=v[s>max(1e-10,s[0]*1e-8)]
    p=x.astype(np.float64);q=p-B.T@(B@p);n=np.linalg.norm(q)
    if n<=1e-7:return None,int(good.sum()),0.
    q=unit(q);cos=float(np.clip(p@q,-1.,1.))
    if mode=='protect': return q.astype(np.float32),int(good.sum()),cos
    # sham same angle to same current x as hard projection in this sham's
    # actual owner. Uses independent predeclared nuisance tangent, not labels.
    rr=np.random.default_rng(seed*100003+event)
    t=rr.standard_normal(D);p=unit(p);t=unit(t-p*(p@t))
    q=unit(cos*p+math.sqrt(max(0.,1-cos*cos))*t)
    return q.astype(np.float32),int(good.sum()),cos
def proposal(W,x,err,target):
    # native multiply-then-add and exact independently measured represented norm.
    norm=float(torch.linalg.vector_norm(torch.from_numpy(x))*torch.linalg.vector_norm(err))
    if norm<=1e-10: return None
    gain=target/norm
    if not 0<gain<=.25:return None
    C=W.clone();raw,measured=_update_projector(C,torch.from_numpy(x),err,gain)
    actual=float(torch.linalg.vector_norm((C-W).double()))
    if abs(actual-measured)>TOL_ABS+TOL_REL*actual:raise AssertionError('writer norm mismatch')
    return C,actual,gain,raw,measured
def evaluate(W,P,drift,Y,route,cohort,observed,shift,source_mode='current'):
    rows=[]
    for i,r,c,wrapper in cohort:
        key=(i,r,c);target=int(Y[key]);ref=source_hash(key if source_mode!='swapped' else (key[0],key[1],1-key[2]),2 if source_mode=='stale' else 1);authorized=observed.get(key)==ref
        x=feature(P,drift,key,wrapper,0,None,route,shift)
        s=torch.from_numpy(x)@W;w=int(s.argmax())
        # Actual free prefix committed here; cannot teach-force correct prefix on read.
        second=None;w2=None
        if w!=EOS:
            second=feature(P,drift,key,wrapper,1,w,route,shift)
            s2=torch.from_numpy(second)@W;w2=int(s2.argmax())
        correct=w==target and w2==EOS
        rows.append(dict(key=key,wrapper=wrapper,target=target,authorized=authorized,
            winner=w,continuation=w2,exact=correct,score_sha=sha(s.numpy()),
            content_margin=float(s[target]-torch.cat((s[:target],s[target+1:])).max()),
            source_ref=ref,source_mode=source_mode,read_sha=sha(x)))
    return rows
def stats(rows):
    a=[r for r in rows if r['authorized']]
    pairs={}
    for r in a:pairs.setdefault((r['key'][0],r['key'][1],r['wrapper']),[]).append(r)
    p=[v for v in pairs.values() if len(v)==2 and len({r['key'][2] for r in v})==2]
    return dict(n=len(rows),authorized=len(a),exact=sum(r['exact'] for r in a),
                raw_exact=sum(r['exact'] for r in rows),onset=sum(r['winner']==r['target'] for r in a),
                eos_first=sum(r['winner']==EOS for r in a),paired=sum(all(r['exact'] for r in v) for v in p),pairs=len(p),refused=len(rows)-len(a))
def run(seed,negative,out):
    rng,P,Y,init,drift=world(seed,negative)
    arms={(r,p):init.clone() for r in ROUTES for p in POLICIES}
    banks={r:[] for r in ROUTES};pending={r:{} for r in ROUTES};observed={}
    A=[(i,r,c) for i in range(8) for r in range(2) for c in range(2)]
    # Four unobserved combinations are deliberately left out of new B.
    B=[(i,r,c) for i in range(8,16) for r in range(2) for c in range(2)
       if (i,r,c) not in ((8,0,1),(9,1,0),(10,0,0),(11,1,1))]
    old=[(*k,4) for k in A];new=[(*k,5) for k in B]
    missing=[(i,r,c,5) for i in range(8,16) for r in range(2) for c in range(2) if (i,r,c) not in B]
    events=[];event=0;closure=0
    def panel(stage):
        result={}
        for rp,W in arms.items():
            r,p=rp;types={'old_clean':(old,0.),'old_drift':(old,.35),'new_clean':(new,0.),'new_drift':(new,.35),'unobserved':(missing,.35),'source_swapped':(old,0.),'source_stale':(old,0.)}
            result['/'.join(rp)]={}
            for name,(cases,shift) in types.items():
                rows=evaluate(W,P,drift,Y,r,cases,observed,shift,{'source_swapped':'swapped','source_stale':'stale'}.get(name,'current'))
                result['/'.join(rp)][name]=stats(rows)
                out(dict(kind='panel',seed=seed,negative=negative,stage=stage,arm=rp,cohort=name,rows=rows))
        return result
    initial=panel('initial')
    for stage,keys,repeats in [('A',A,REPEATS_A),('B',B,REPEATS_B)]:
        for wave in range(repeats):
            for idx in rng.permutation(len(keys)):
                key=keys[idx];target=int(Y[key]);wrapper=wave%2 if stage=='A' else 2+wave%2
                shift=0. if stage=='A' else .12*wave
                observed[key]=source_hash(key)
                lesson_success=True;lesson_pending={}
                for pos in (0,1):
                    prefix=None if pos==0 else target;t=target if pos==0 else EOS
                    proposed={};details={}
                    for rp,W in arms.items():
                        r,p=rp;x=feature(P,drift,key,wrapper,pos,prefix,r,shift)
                        s=torch.from_numpy(x)@W;err=-s.softmax(0);err[t]+=1
                        bank=banks[r] if stage=='B' else []
                        f,count,cos=direction(x,W,bank,p,seed,event)
                        details[rp]=(x,err,f,count,cos)
                    chosen=None
                    # common schedule set before any current heldout outcome;
                    # reduce same dose in all arms on support/refusal, never
                    # grant a larger learning step to candidate.
                    for k in range(16):
                        budget=DOSE/(2**k);trial={}
                        for rp,W in arms.items():
                            x,err,f,count,cos=details[rp]
                            if f is None:break
                            q=proposal(W,f,err,budget)
                            if q is None:break
                            C,n,g,raw,measured=q
                            if abs(n-budget)>TOL_ABS+TOL_REL*budget:break
                            r,p=rp
                            if stage=='B' and p=='protect' and count:
                                X=np.stack([a['x'] for a in banks[r]]);T=np.asarray([a['target'] for a in banks[r]])
                                m=margins(W,X,T);m2=margins(C,X,T);good=m>1e-6
                                if np.any(m2[good]<m[good]-2e-6):break
                            trial[rp]=q
                        if len(trial)==len(arms):chosen=(budget,trial,k);break
                    rec=[]
                    if chosen is None:
                        closure+=1;lesson_success=False
                        out(dict(kind='refusal',seed=seed,negative=negative,stage=stage,event=event,key=key,pos=pos))
                    else:
                        budget,trial,k=chosen
                        for rp,W in arms.items():
                            C,n,g,raw,measured=trial[rp];x,err,f,count,cos=details[rp]
                            old_slack=None
                            if stage=='B' and banks[rp[0]]:
                                xx=np.stack([a['x'] for a in banks[rp[0]]]);tt=np.asarray([a['target'] for a in banks[rp[0]]]);mm=margins(W,xx,tt);mm2=margins(C,xx,tt);gg=mm>1e-6
                                old_slack=float((mm2-mm)[gg].min()) if gg.any() else None
                            if stage=='A' and wave==repeats-1 and rp[1]=='stock':
                                lesson_pending[rp[0],pos]=dict(ref=source_hash(key),target=t,x=x.copy(),event=event,writer_sha=sha(C.numpy()))
                            rec.append(dict(arm=rp,old_min_delta=old_slack,actual=n,gain=g,raw=raw,writer_norm=measured,source_read_sha=sha(x),direction_sha=sha(f),
                                            error_sha=sha(err.numpy()),positive_old=count,cos=cos,before_sha=sha(W.numpy()),after_sha=sha(C.numpy())))
                            arms[rp]=C
                        out(dict(kind='writer',seed=seed,negative=negative,stage=stage,event=event,key=key,source_ref=source_hash(key),wrapper=wrapper,pos=pos,shift=shift,target=t,budget=budget,reductions=k,arms=rec))
                    event+=1
                if stage=='A' and wave==repeats-1 and lesson_success:
                    assert len(lesson_pending)==len(ROUTES)*2
                    for (route,pos),anchor in lesson_pending.items():pending[route][key,pos]=anchor
        if stage=='A':
            # store exactly one actual train-wrapper observation per old source
            # and teacher position, no heldout. All arms received identical A
            # writer direction and source schedule before this baseline.
            for r in ROUTES:
                assert torch.equal(arms[r,'stock'],arms[r,'protect']) and torch.equal(arms[r,'stock'],arms[r,'sham'])
                for k in sorted(pending[r]): banks[r].append(pending[r][k])
                assert len(banks[r])<=MAX_BANK
            mid=panel('A')
    final=panel('B')
    return dict(seed=seed,negative=negative,event_count=event,refusals=closure,initial=initial,A=mid,B=final,
        budget=dict(projector_bytes=init.numel()*4,feature_matrix_bytes=P.nbytes,anchor_bytes=MAX_BANK*D*4,anchor_rows=MAX_BANK,anchor_metadata_bytes_lower_bound=MAX_BANK*(32+8+8+32),common_nominal_dose=DOSE))
def test():
    _,P,Y,W,drift=world(SEEDS[0],False)
    k=(1,0,0);x=feature(P,drift,k,0,0,None,'factor')
    assert np.array_equal(x,feature(P,drift,k,0,0,None,'factor'))
    assert not np.array_equal(x,feature(P,drift,(1,0,1),0,0,None,'factor'))
    try: feature(P,drift,k,0,1,None,'factor')
    except ValueError:pass
    else:raise AssertionError('prefix authority')
    e=torch.tensor([1.,-1.,0.,0.,0.,0.,0.]);C,n,*_=proposal(W,x,e,DOSE)
    assert abs(n-DOSE)<TOL_ABS and not torch.equal(W,C)
    # Construct genuinely positive old anchor and source-neutral sham.
    left=torch.zeros_like(W);left[:,0]=torch.from_numpy(x)
    b=[dict(x=x,target=0)];y=feature(P,drift,(2,0,0),0,0,None,'factor')
    v,count,cos=direction(y,left,b,'protect',1,0);h,c,d=direction(y,left,b,'sham',1,0)
    assert count==c==1 and abs(float(x@v))<2e-6 and abs(cos-d)<1e-8
    assert abs(float(y@v)-float(y@h))<2e-6
    assert direction(x,left,b,'protect',1,0)[0] is None
    obs={k:source_hash(k)};rows=[(*k,4)]
    assert evaluate(W,P,drift,Y,'factor',rows,obs,0.)[0]['authorized']
    assert all(not evaluate(W,P,drift,Y,'factor',rows,obs,0.,m)[0]['authorized'] for m in ('swapped','stale'))
    assert not evaluate(W,P,drift,Y,'factor',rows,{},0.)[0]['authorized']
    return '9 controls PASS: deterministic/binding, invalid prefix, native rounded writer, null, sham angle, degenerate refusal, swapped, stale, unknown source'
def main():
    p=argparse.ArgumentParser();p.add_argument('--test',action='store_true');p.add_argument('--raw');p.add_argument('--compact',action='store_true');a=p.parse_args()
    torch.set_num_threads(1);print(test(),file=sys.stderr)
    if a.test:return
    h=hashlib.sha256();counts={};norm_audit=dict(writers=0,reduced=0,max_pair_delta=0.,max_nominal_delta=0.,min_budget=DOSE,protect_worst_old_delta=0.,sham_worst_old_delta=0.,stock_worst_old_delta=0.,cumulative_budget=0.)
    f=open(a.raw,'x') if a.raw else None
    def out(v):
        b=(json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
        h.update(b);k=v['kind'];counts[k]=counts.get(k,0)+1
        if v['kind']=='writer':
            a=v['arms'];budget=v['budget'];ns=[r['actual'] for r in a];norm_audit['writers']+=1;norm_audit['reduced']+=v['reductions']>0;norm_audit['max_pair_delta']=max(norm_audit['max_pair_delta'],max(ns)-min(ns));norm_audit['max_nominal_delta']=max(norm_audit['max_nominal_delta'],max(abs(n-budget) for n in ns));norm_audit['min_budget']=min(norm_audit['min_budget'],budget);norm_audit['cumulative_budget']+=budget
            for row in a:
                if row['old_min_delta'] is not None:
                    k=row['arm'][1]+'_worst_old_delta';norm_audit[k]=min(norm_audit[k],row['old_min_delta'])
        if f:f.write(b.decode())
    try:
        results=[run(seed,neg,out) for neg in (False,True) for seed in SEEDS]
        if a.compact:
            for result in results:
                for stage in ('initial','A','B'):
                    for arm,cohorts in result[stage].items():
                        result[stage][arm]={name:[v['n'],v['authorized'],v['exact'],v['raw_exact'],v['paired'],v['pairs']] for name,v in cohorts.items()}
        print(json.dumps(dict(results=results,raw_sha256=h.hexdigest(),raw_counts=counts,norm_audit=norm_audit),sort_keys=True,allow_nan=False))
    finally:
        if f:f.close()
if __name__=='__main__':main()
