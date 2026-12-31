"""M217: prospective physical memory from consecutive fixed-time observed
KIT windows; predict continuous later angular displacement, no caption,
future frame, whole clip duration or direction label in the cue. Train on
disjoint source actors and choose model/abstention solely on CAL actors.
Overlapping clips/actors are never treated as independent measurements.
"""
import argparse,json
from pathlib import Path
import numpy as np
from .benchmark_kit_motion_caption import rows

def wrap(z):
    return np.arctan2(np.sin(z),np.cos(z))

def windows(rs):
    A=[];Y=[];B=[];S=[];C=[]
    for r in rs:
        t=r['time']-r['time'][0];a=r['angles']; yaw=r['rotation'][:,2]
        for end in np.arange(.5,t[-1]-.75+1e-10,.75):
            pre=np.flatnonzero((t>=end-.5)&(t<end))
            post=np.flatnonzero((t>=end)&(t<end+.75))
            if len(pre)<8 or len(post)<8:continue
            # Explicit root yaw rate is an observed physical signal; root
            # orientation itself is omitted. Independent transfer aims to
            # improve over simply continuing that observed angular rate.
            segments=np.array_split(pre,2);cue=[];rates=[]
            for q in segments:
                dt=np.diff(t[q]);ang=a[q];v=wrap(np.diff(ang,axis=0))/dt[:,None]
                omega=wrap(np.diff(yaw[q]))/dt
                cue.extend(np.r_[np.sin(ang).mean(0),np.cos(ang).mean(0),np.tanh(v.mean(0)/4),np.tanh(abs(v).mean(0)/4),np.tanh(omega.mean()/4),np.tanh(abs(omega).mean()/4)])
                rates.append(float(omega.mean()))
            target=float(wrap(np.diff(yaw[post])).sum()/(t[post[-1]]-t[post[0]])*.75)
            # Target measured later; only preceding samples feed model.
            A.append(cue);Y.append(target);B.append([np.mean(rates)*.75,rates[-1]*.75]);S.append(r['group']);C.append(r['id'])
    return np.asarray(A),np.asarray(Y),np.asarray(B),np.asarray(S),np.asarray(C)

def panel(seed,X,Y,B,G,C):
    rng=np.random.default_rng(seed);groups=list(rng.permutation(np.unique(G)))
    n=len(groups);fit,cal,held=[set(z) for z in (groups[:int(.6*n)],groups[int(.6*n):int(.8*n)],groups[int(.8*n):])]
    fi,ca,he=[np.flatnonzero(np.isin(G,list(s))) for s in (fit,cal,held)]
    assert not fit&cal and not fit&held and not cal&held
    def weights(ix):
        _,rev,count=np.unique(G[ix],return_inverse=True,return_counts=True)
        return 1/count[rev]
    def loss(p,ix):
        return float(np.average((p-Y[ix])**2,weights=weights(ix)))
    b_i=min(range(2),key=lambda j:loss(B[ca,j],ca));base=B[:,b_i]
    # Group-balanced FIT source weights, ridge predicted residual instead
    # of overwriting causal local extrapolation. Pure geometry and random
    # source-misassociation controls use the same dimension/budget.
    w=weights(fi);w=w/w.mean();w=np.sqrt(w)
    mu=np.average(X[fi],axis=0,weights=w*w);sd=np.maximum(np.sqrt(np.average((X[fi]-mu)**2,axis=0,weights=w*w)),.05)
    A=(X-mu)/sd;R=Y-base;opts=[];metrics={}
    # A bijection of measured source rows: sort by actor, rotate by
    # largest group so no row receives its own actor's target.
    order=np.argsort(G[fi],kind='stable');counts=np.unique(G[fi],return_counts=True)[1];shift=int(max(counts))
    if shift*2>len(fi):raise ValueError('dominant source actor cannot be deranged')
    shuffled=np.empty(len(fi),dtype=int);shuffled[order]=fi[np.roll(order,shift)]
    assert len(set(shuffled))==len(fi) and np.all(G[shuffled]!=G[fi])
    def score(p,ix):
        active=abs(Y[ix])>=.2;meaning=np.sign(Y[ix]);pred=np.where(abs(p)>=.2,np.sign(p),0.)
        return dict(n=len(ix),mse=loss(p,ix),active=int(active.sum()),correct_active=int(np.sum(active&(pred==meaning))),wrong_active=int(np.sum(active&(pred==-meaning))),refused_active=int(np.sum(active&(pred==0))),false_neutral=int(np.sum(~active&(pred!=0))))
    for dim in (64,256,512):
        Z=A@rng.choice((-1.,1.),size=(X.shape[1],dim))/np.sqrt(X.shape[1]);Z=np.tanh(Z)
        for lam in (.1,1.,10.,100.):
            Aw=Z[fi]*w[:,None];inv=np.linalg.solve(Aw.T@Aw+lam*np.eye(dim),Aw.T)
            # Constant target prediction is an equally measured baseline,
            # candidate gain can be zero when CAL does not justify learning.
            W=inv@(R[fi]*w);Ws=inv@(R[shuffled]*w)
            dc=Z[ca]@W;dh=Z[he]@W;ds=Z[he]@Ws
            for gain in (0.,.25,.5,1.):
                cost=loss(base[ca]+gain*dc,ca)
                opts.append((cost,dim,lam,gain,dc,dh,ds))
    best=min(opts,key=lambda x:(x[0],x[1],x[3],x[2]))
    cost,dim,lam,gain,dc,dh,ds=best
    pc=base[ca]+gain*dc;ph=base[he]+gain*dh
    # A strictly CAL-derived magnitude guard: admit at least two distinct
    # source actors per sign, with no wrong admitted CAL examples. This is
    # observed calibration only, not a population-confidence guarantee.
    gates={}
    for sign in (-1,1):
        gates[sign]=None
        for cut in sorted(set([.2]+[float(abs(x)) for x in pc if abs(x)>=.2])):
            keep=(sign*pc>=cut)
            if np.sum(keep)>=2 and len(set(G[ca][keep]))>=2 and np.all(sign*Y[ca][keep]>=.2):
                gates[sign]=cut;break
    def strict(p,ix):
        admit=np.zeros(len(ix),bool)
        for sign,cut in gates.items():
            if cut is not None:admit|=sign*p>=cut
        correct=admit&(np.sign(p)==np.sign(Y[ix]))&(abs(Y[ix])>=.2)
        return dict(admitted=int(admit.sum()),correct=int(correct.sum()),wrong=int((admit&~correct).sum()),admitted_groups=len(set(G[ix][admit])))
    return dict(seed=seed,groups=[len(fit),len(cal),len(held)],windows=[len(fi),len(ca),len(he)],clips=[len(set(C[i])) for i in (fi,ca,he)],base_choice=b_i,cal_base=loss(base[ca],ca),cal_selected=cost,selected=dict(dim=dim,lambda_=lam,gain=gain),held_base=score(base[he],he),held_zero=score(np.zeros(len(he)),he),held_learned=score(ph,he),held_mispaired=score(base[he]+gain*ds,he),gates=gates,cal_strict=strict(pc,ca),held_strict=strict(ph,he))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--limit',type=int);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    rs,manifest=rows(a.assets,a.limit);X,Y,B,G,C=windows(rs)
    panels=[]
    for seed in range(217101,217152,10):
        r=panel(seed,X,Y,B,G,C);panels.append(r);print(seed,r['selected'],r['held_base'],r['held_learned'],r['held_strict'],flush=True)
    a.out.write_text(json.dumps(dict(scope='prospective source actor separated angular displacement, fixed .5s prior and .75s later windows, group balanced FIT residual and CAL selection, no text or future raw at query',source='https://doi.org/10.1089/big.2016.0028',manifest=manifest,total_windows=len(X),unique_clips=len(set(C)),unique_groups=len(set(G)),panels=panels,complete=True),indent=2,sort_keys=True)+'\n')
