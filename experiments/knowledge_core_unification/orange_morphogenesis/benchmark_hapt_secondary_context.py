"""M80 secondary measured pre-state observation on ambiguous current state
source-observed directed transition chart. Atomic state identity externally
witnessed; no requested action ID or hidden target vector at query.
"""
from pathlib import Path
import argparse,json
import numpy as np
from .benchmark_hapt_effects import load,HAPT_SHA,vector
from .benchmark_hapt_directed_roles import STATES,SYN
from .benchmark_sensor_state_geometry import feature as state_feature
from .benchmark_scope_operator import Native,NAMES
from .benchmark_bpe_geometry_acquisition import feature
from .local_dendritic_intervention import unit
from .numeric_leaf_support import threshold,qualify
from .cue_grounded_refinement import relmse
from .hapt_secondary_state import load_secondary
STATES0=tuple(sorted(SYN));GOALS=tuple((a,b) for a,b in STATES.values())
def classify(x,protos):
    # Individual prototypes may express real subject variation rather than
    # a single mean that loses the nearest physically compatible state.
    score=np.array([max(float(unit(x)@unit(v)) for v in protos[s]) for s in STATES0]);ix=np.argsort(score)[::-1]
    return STATES0[int(ix[0])],float(score[ix[0]]-score[ix[1]]),float(score[ix[0]])
def run(seed,events,users,n,secondary):
    rng=np.random.default_rng(seed);u=list(rng.permutation(users));parts={'state_fit':u[:8],'state_cal':u[8:13],'trans_fit':u[13:21],'trans_cal':u[21:25],'held':u[25:]};names=[x for x in dict.fromkeys(NAMES.split()) if len(n.ids(x))==1];names=list(rng.permutation(names));pools={p:names[i*20:(i+1)*20] for i,p in enumerate(parts)}
    memo={};cache={}
    for s in u:
        for a,pair in STATES.items():
            r=events[s,a];b=r['before'];q=r['after'];bv=np.asarray(vector(b,b,256,'boundary_state'));av=np.asarray(vector(q,b,256,'boundary_state'));early=secondary.get((s,a));cache[s,a]=dict(pair=pair,before=bv,after=av,delta=av-bv,raw=b,geometry=state_feature(b,'gravity_dynamic'),source=events[s,a]['source'],early=None if early is None else dict(before=np.asarray(vector(early,early,256,'boundary_state')),geometry=state_feature(early,'gravity_dynamic')))
    def views(word,part):
        key=tuple(n.ids(word))
        if key not in memo:
            v=n.views(key);memo[key]=(np.asarray(feature(v,'position_map')),unit(np.sum([unit(x) for x in v],axis=0)))
        a,b=rng.choice(pools[part],size=2,replace=False);vv=n.views(n.ids(a)+n.ids(b));nu=(np.asarray(feature(vv,'position_map')),unit(np.sum([unit(x) for x in vv],axis=0)))
        return (unit(memo[key][0]+.25*nu[0]),unit(memo[key][1]+.25*nu[1]),len(key))
    def cue(state,part,alias=False):return views(SYN[state] if alias else state,part)
    def unknown(word,part):return views(word,part)
    # Learned source state evidence from stable actual previous posture
    # windows only, independently from transition training observations.
    geom={s:[] for s in STATES0};raw={s:[] for s in STATES0};lex={s:[] for s in STATES0};lex2={s:[] for s in STATES0};lens={s:set() for s in STATES0}
    for p in parts['state_fit']:
        for a,(before,after) in STATES.items():
            r=cache[p,a];geom[before].append(r['geometry']);raw[before].append(r['before'])
            for alias in (False,True):
                q=cue(before,'state_fit',alias);lex[before].append(q[0]);lex2[before].append(q[1]);lens[before].add(q[2])
    # Compare numeric state geometry, choose on independent state CAL.
    state_opts=[]
    for mode,protos in [('gravity_dynamic',geom),('raw',raw)]:
        records=[]
        for p in parts['state_cal']:
            for a,(before,after) in STATES.items():
                r=cache[p,a];x=r['geometry'] if mode=='gravity_dynamic' else r['before'];pred,margin,support=classify(x,protos);records.append((margin,support,int(pred==before)))
        th=threshold(records);state_opts.append((0 if th is None else th[2],mode,protos,th))
    _,mode,protos,state_gate=max(state_opts,key=lambda x:x[0])
    def scores(x,protos):return {s:max(float(unit(x)@unit(v)) for v in protos[s]) for s in STATES0}
    # Empirical set of physically plausible current states: minimum observed
    # class support on separate CAL for both views. The two projections are
    # derived from one source measurement, not independent evidence.
    lower={}
    for s in STATES0:
        q=[cache[p,a] for p in parts['state_cal'] for a in STATES if cache[p,a]['pair'][0]==s]
        lower[s]=(min(scores(r['geometry'],geom)[s] for r in q),min(scores(r['before'],raw)[s] for r in q))
    def plausible(r):
        g=scores(r['geometry'],geom);b=scores(r['before'],raw)
        return {s for s in STATES0 if g[s]>=lower[s][0] and b[s]>=lower[s][1]}
    early_lower={};early_records=[]
    for s in STATES0:
        q=[cache[p,a]['early'] for p in parts['state_cal'] for a in STATES if cache[p,a]['pair'][0]==s and cache[p,a]['early'] is not None]
        if q:
            early_lower[s]=(min(scores(r['geometry'],geom)[s] for r in q),min(scores(r['before'],raw)[s] for r in q))
            for r in q:
                p,m,v=classify(r['geometry'] if mode=='gravity_dynamic' else r['before'],protos);early_records.append((m,v,int(p==s)))
    early_gate=threshold(early_records) if early_records else None
    def early_plausible(r):
        if r is None:return set()
        g=scores(r['geometry'],geom);b=scores(r['before'],raw)
        return {s for s in early_lower if g[s]>=early_lower[s][0] and b[s]>=early_lower[s][1]}
    def lexical(q,dual=False):
        a,m,s=classify(q[0],lex)
        if not dual:return a,m,s
        b,m2,s2=classify(q[1],lex2)
        if a!=b or q[2] not in lens[a]:return None,0.,-1.
        return a,min(m,m2),min(s,s2)
    positive=[]
    for p in parts['state_cal']:
        for a,(before,after) in STATES.items():
            for alias in (False,True):positive.append((cue(before,'state_cal',alias),before))
    old_neg=[unknown(word,'state_cal') for word in ('walking','jogging','kneeling','reaching','jumping','folding','bending','dancing')]
    extended=('running','climbing','crouching','squatting','leaning','sleeping','stretching','stooping','crawling','balancing','resting','lifting','swimming','driving','typing','writing','reading','drinking','eating','singing','talking','turning','shaking','kicking','stand on one foot','sit on the floor','lie face down','stand beside a chair','sit near the wall','walk uphill','kneel down','roll onto the back')
    new_neg=[unknown(w,'state_cal') for w in extended]
    def gate(dual,neg):
        vals=[]
        for q,t in positive:
            a,m,s=lexical(q,dual);vals.append((m,s,int(a==t)))
        for q in neg:
            a,m,s=lexical(q,dual)
            if a is not None:vals.append((m,s,0))
        return threshold(vals)
    lex_gate=gate(False,old_neg);expanded_gate=gate(False,old_neg+new_neg);dual_gate=gate(True,old_neg+new_neg)
    # Per source-context+goal measured conditional residual. Selection on
    # disjoint transition CAL; labels only supply witnessed source roles.
    charts={};chart_cal={}
    for key in GOALS:
        f=[cache[s,a] for s in parts['trans_fit'] for a in STATES if cache[s,a]['pair']==key];c=[cache[s,a] for s in parts['trans_cal'] for a in STATES if cache[s,a]['pair']==key]
        b=np.stack([r['before'] for r in f]);y=np.stack([r['delta'] for r in f]);bc=np.stack([r['before'] for r in c]);yc=np.stack([r['delta'] for r in c]);mu=b.mean(0);mean=y.mean(0);xc=b-mu;yc0=y-mean;opts=[(float(np.mean(relmse(mean,yc))),0.,None)]
        for l in (.1,1.,10.):
            w=xc.T@np.linalg.solve(xc@xc.T+l*np.eye(len(xc)),yc0);z=(bc-mu)@w+mean;opts.append((float(np.mean(relmse(z,yc))),l,w))
        cost,l,w=min(opts,key=lambda x:x[0]);charts[key]=(mu,mean,w);chart_cal[str(key)]=dict(ridge=l,mse=cost,flat_mse=opts[0][0])
    def chart(key,b):
        mu,mean,w=charts[key];return mean if w is None else mean+(b-mu)@w
    held=[];same=[];negatives=[]
    for person in parts['held']:
        for a,(before,after) in STATES.items():
            r=cache[person,a]
            for alias in (False,True):
                held.append((r,cue(after,'held',alias)))
                same.append((r,cue(before,'held',alias)))
            for w in ('walking backward','running fast','kneeling down','jumping up','clapping hands','turning around','jog','dance','crawl','climb','swim','drive','balance','stretch','lean','kneel','squat','rest','sleep','write','read','speak','chew','kick'):
                negatives.append((r,unknown(w,'held')))
    metrics={}
    for arm in ('near_only','active_secondary'):
        good=wrong=refused=bad_same=bad_ood=0;err=[];oracle=[];goal_good=state_good=0;wrong_sign=0
        asked=set();extra_queries=0;unavailable=0
        def route(r,q):
            nonlocal extra_queries,unavailable
            x=r['geometry'] if mode=='gravity_dynamic' else r['before'];a,am,asup=classify(x,protos);b,bm,bsup=lexical(q,False)
            if b is None or not qualify(expanded_gate,bm,bsup):return None
            st=plausible(r)
            if qualify(state_gate,am,asup) and st=={a}:
                return (a,b) if a!=b and (a,b) in charts else None
            if arm=='near_only':return None
            # Only acquire a second observation if near evidence did not
            # already resolve the state. A definite same-state no-op does
            # not consult another frame to manufacture an action.
            asked.add(r['source']);extra_queries+=1
            if r['early'] is None:unavailable+=1;return None
            ep=r['early'];e,em,es=classify(ep['geometry'] if mode=='gravity_dynamic' else ep['before'],protos)
            shared=st&early_plausible(ep)
            if shared!={e} or not qualify(early_gate,em,es) or e==b:return None
            return (e,b) if (e,b) in charts else None
        # Same held samples and cues across controls, fixed per alias.
        # Predicted chart is never chosen with held physical effect.
        for r,q in held:
            key=route(r,q)
            if key is None:refused+=1;continue
            good+=int(key==r['pair']);wrong+=int(key!=r['pair']);p=chart(key,r['before']);err.append(float(relmse(p,r['delta'])));oracle.append(float(relmse(chart(r['pair'],r['before']),r['delta'])));wrong_sign+=int(p@r['delta']<=0)
        for r,q in same:
            bad_same+=int(route(r,q) is not None)
        for r,q in negatives:
            bad_ood+=int(route(r,q) is not None)
        metrics[arm]=dict(good=good,wrong=wrong,refused=refused,wrong_sign=wrong_sign,relative_mse=float(np.mean(err)) if err else None,oracle_same_coverage=float(np.mean(oracle)) if oracle else None,invalid_same_state=bad_same,unsupported_goal=bad_ood,secondary_requests=extra_queries,secondary_unique=len(asked),secondary_unavailable=unavailable)
    assert n.initial==n.pins();return dict(seed=seed,participants={p:len(ss) for p,ss in parts.items()},state_mode=mode,state_gate=state_gate,lex_gate=lex_gate,expanded_gate=expanded_gate,dual_gate=dual_gate,state_lower=lower,early_gate=early_gate,early_available=sum(cache[s,a]['early'] is not None for s in parts['held'] for a in STATES),charts=chart_cal,held=len(held),same_state=len(same),unsupported=len(negatives),metrics=metrics)
if __name__=='__main__':
    c=argparse.ArgumentParser();c.add_argument('--assets',type=Path,required=True);c.add_argument('--out',type=Path,required=True);a=c.parse_args();events,users,secondary=load_secondary(a.assets/'hapt'/'hapt.zip');rows=[]
    for seed in (75101,75111,75121,75131,75141,75151):
        n=Native(a.assets,seed);r=run(seed,events,users,n,secondary);rows.append(r);print(r,flush=True)
    a.out.write_text(json.dumps(dict(scope='active offline secondary actual measured pre-frame only when primary plausible state ambiguous, strict state set intersection, same source correlated observation',source='https://doi.org/10.24432/C54G7M',archive_sha=HAPT_SHA,panels=rows),indent=2,sort_keys=True)+'\n')
