"""ASAP detached controlled decision experiment. No physical/native ticks."""
import numpy as np
import json
from collections import defaultdict

N=8
NOPS=6
NAMES=('hkb_expand','near_attractors','role_links','alt_path','ca3_rules','fact_check')
COST=1
def event(seed,i,domain):
    rng=np.random.default_rng(seed*100000+i)
    kind=int(rng.integers(NOPS))
    y=int(rng.integers(N))
    complex_=bool(rng.random()<.55)
    diag=rng.normal(0,.52,NOPS)
    diag[kind]+=1.25 if complex_ else .8
    if domain=='shift':
        # deliberate covariate shift: less distinctive diagnostic signatures.
        diag[kind]-=.5
    logits=rng.normal(0,.7,N)
    logits[y]+=.95 if complex_ else 2.4
    chemistry=rng.uniform(0,1,4) # independent of label, Dp NE 5HT and energy.
    return (seed,i,kind,y,complex_,domain,diag,logits,chemistry)
def evidence(ev,logits,action,depth):
    seed,i,k,y,complex_,dom,diag,_,chem=ev
    rng=np.random.default_rng(seed*10000000+i*100+depth*10+action)
    z=rng.normal(0,.65,N)
    # This fixture explicitly models complementary task-relevant evidence.
    z[y]+=(2.0 if action==k else .15) if complex_ else (.8 if action==k else .15)
    # In challenging cases, unhelpful observations can favor current distractors.
    if action!=k and complex_:
        alt=int(np.argmax(np.where(np.arange(N)==y,-1e9,logits)))
        z[alt]+=.25
    return logits+z
def probs(z):
    a=np.exp(z-np.max(z))
    return a/a.sum()
def feature(diag,z,history):
    p=probs(z)
    p_sort=np.sort(p)
    h=np.zeros(NOPS)
    for act in history: h[act]+=1
    return np.r_[1.,diag,p_sort[-1],p_sort[-1]-p_sort[-2],
                 -np.sum(p*np.log(p+1e-12)),h,np.size(history)]
def correct(z,y): return int(np.argmax(z)==y)
def fit(events):
    xs=defaultdict(list); ys=defaultdict(list)
    for ev in events:
        y=ev[3]; d=ev[6]; z=ev[7]
        for history,logits in [((),z)]+[((a,),evidence(ev,z,a,1)) for a in range(NOPS)]:
            depth=len(history)+1
            x=feature(d,logits,history)
            for a in range(NOPS):
                q=evidence(ev,logits,a,depth)
                # Proper score bonus rewards improvement even if argmax unchanged.
                gain=(correct(q,y)-correct(logits,y))+.1*(np.log(probs(q)[y]+1e-12)-np.log(probs(logits)[y]+1e-12))-.015*COST
                xs[depth,a].append(x);ys[depth,a].append(gain)
    weights={}; fixed={}
    for depth in (1,2):
        for a in range(NOPS):
            X=np.asarray(xs[depth,a]); Y=np.asarray(ys[depth,a])
            reg=np.eye(X.shape[1])*10;reg[0,0]=1e-6
            weights[depth,a]=np.linalg.solve(X.T@X+reg,X.T@Y)
        fixed[depth]=max(range(NOPS),key=lambda a:np.mean(ys[depth,a]))
    return weights,fixed
def predict(weights,diag,logits,history):
    depth=len(history)+1
    x=feature(diag,logits,history)
    return np.array([x@weights[depth,a] for a in range(NOPS)])
def chemical_gate(chem):
    dp,ne,ht,energy=chem
    return .10*dp+.07*ne-.12*ht+.12*(energy-.5)
def policy(weights,fixed,events,arm,threshold=0.0,chemistry=False):
    # Sequential hard-total budget. Decision sees only current observation,
    # prior actions, and remaining compute allocation. No future cases/targets.
    remain=len(events); rows=[]
    for i,ev in enumerate(events):
        y=ev[3]; diag=ev[6]; z=ev[7].copy(); chem=ev[8]
        history=[]; gains=[]; nleft=len(events)-i-1
        z0=z.copy()
        rng=np.random.default_rng(ev[0]*100000+ev[1]+314159)
        for depth in (1,2):
            pred=predict(weights,diag,z,tuple(history))
            a=int(np.argmax(pred)) if arm in ('adaptive_op','fixedop2') else fixed[depth]
            if arm in ('random','fixedrandom2'): a=int(rng.integers(NOPS))
            if arm.startswith('fixed'):
                take=depth<int(arm[-1])
            else:
                floor=max(0,remain-2*nleft)
                feasible=remain>0
                forced=floor>0
                if arm in ('random','random_depth'):
                    take=bool(rng.random()<.5)
                else:
                    # Chemistry modifies spend preference only, never confidence,
                    # evidence, learned correctness or action utility.
                    adjust=chemical_gate(chem) if chemistry else 0
                    debt=(len(events)-remain)-i
                    price=threshold+.25*debt/np.sqrt(i+1)
                    take=bool(pred[a]+adjust>=price)
                take=feasible and (forced or take)
                if not take: break
                remain-=1
            if not take: break
            prev=z; z=evidence(ev,z,a,depth); history.append(a)
            gains.append(correct(z,y)-correct(prev,y))
        rows.append(dict(correct=correct(z,y),initial=correct(z0,y),
                         conf=float(np.max(probs(z))),complex=ev[4],kind=ev[2],domain=ev[5],
                         ticks=1+len(history),work=1+len(history),actions=history,gains=gains))
    if not arm.startswith('fixed'): assert remain==0
    return rows
def aggregate(rows):
    n=len(rows); a=np.array([r['correct'] for r in rows]);c=np.array([r['conf'] for r in rows])
    ece=sum(abs(a[(c>=lo)&(c<lo+.1000001)].mean()-c[(c>=lo)&(c<lo+.1000001)].mean())*int(((c>=lo)&(c<lo+.1000001)).sum())/n for lo in np.arange(0.,1.,.1) if ((c>=lo)&(c<lo+.1000001)).any())
    return dict(n=n,correct=int(a.sum()),initial=sum(x['initial'] for x in rows),ticks=sum(x['ticks'] for x in rows),work=sum(x['work'] for x in rows),ece=float(ece),brier=float(np.mean((a-c)**2)),help=sum(g>0 for x in rows for g in x['gains']),harm=sum(g<0 for x in rows for g in x['gains']),neutral=sum(g==0 for x in rows for g in x['gains']),
                simple=[sum(r['correct'] for r in rows if not r['complex']),sum(not r['complex'] for r in rows)],complex=[sum(r['correct'] for r in rows if r['complex']),sum(r['complex'] for r in rows)],depth_hist=[sum(r['ticks']==k for r in rows) for k in (1,2,3)])
def experiment():
    out=[]
    for world in range(8):
        s=17100+world*10
        fit_ev=[event(s,i,'fit') for i in range(180)]
        cal_ev=[event(s+1,i,'cal') for i in range(120)]
        held_ev=[event(s+2,i,'shift' if i%2 else 'held') for i in range(240)]
        w,f=fit(fit_ev); report={}
        for arm,chem in [('fixed1',False),('fixed2',False),('fixed3',False),('fixedop2',False),('fixedrandom2',False),('random',False),('random_depth',False),('adaptive_depth',False),('adaptive_op',False),('adaptive_op',True)]:
            name=arm+('_chem' if chem else '')
            # calibration only, exact mean extra pass 1 across held arms.
            th=0.
            if arm.startswith('adaptive'):
                th=max([-.1,-.05,0,.03,.06,.10,.15,.25,.4],key=lambda t:(sum(x['correct'] for x in policy(w,f,cal_ev,arm,t,chem)),-abs(t)))
            rr=policy(w,f,held_ev,arm,th,chem)
            report[name]=dict(threshold=th,all=aggregate(rr),shift=aggregate([r for r in rr if r['domain']=='shift']),unshifted=aggregate([r for r in rr if r['domain']=='held']))
        out.append(dict(world=world,fit_source=s,cal_source=s+1,held_source=s+2,fixed=f,result=report))
    return dict(status='detached synthetic; no native ticks, no semantic or energy claim',worlds=out)
if __name__=='__main__':
    r=experiment()
    print(json.dumps(r,separators=(',',':'),sort_keys=True))

