"""M92 source-generation authority current receipt check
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
from .goal_context_owner import state_source,transition_source,negative_source,issue_registry,build,read
from .goal_field_receipt import admit,resolve
from .goal_generation_authority import GenerationAuthority
import time
STATES0=tuple(sorted(SYN));GOALS=tuple((a,b) for a,b in STATES.values())
def classify(x,protos):
    # Individual prototypes may express real subject variation rather than
    # a single mean that loses the nearest physically compatible state.
    score=np.array([max(float(unit(x)@unit(v)) for v in protos[s]) for s in STATES0]);ix=np.argsort(score)[::-1]
    return STATES0[int(ix[0])],float(score[ix[0]]-score[ix[1]]),float(score[ix[0]])
def run(seed,events,users,n):
    rng=np.random.default_rng(seed);u=list(rng.permutation(users));parts={'state_fit':u[:8],'state_cal':u[8:13],'trans_fit':u[13:21],'trans_cal':u[21:25],'held':u[25:]};names=[x for x in dict.fromkeys(NAMES.split()) if len(n.ids(x))==1];names=list(rng.permutation(names));pools={p:names[i*20:(i+1)*20] for i,p in enumerate(parts)}
    memo={};cache={};evidence=[]
    for s in u:
        for a,pair in STATES.items():
            r=events[s,a];b=r['before'];q=r['after'];bv=np.asarray(vector(b,b,256,'boundary_state'));av=np.asarray(vector(q,b,256,'boundary_state'));cache[s,a]=dict(pair=pair,before=bv,after=av,delta=av-bv,raw=b,geometry=state_feature(b,'gravity_dynamic'))
    def cue(state,part,alias=False):
        word=SYN[state] if alias else state
        key=tuple(n.ids(word))
        if key not in memo:memo[key]=np.asarray(feature(n.views(key),'position_map'))
        a,b=rng.choice(pools[part],size=2,replace=False);nu=np.asarray(feature(n.views(n.ids(a)+n.ids(b)),'position_map'))
        return unit(memo[key]+.25*nu)
    def unknown(word,part):
        key=tuple(n.ids(word));x=np.asarray(feature(n.views(key),'position_map'));a,b=rng.choice(pools[part],size=2,replace=False);nu=np.asarray(feature(n.views(n.ids(a)+n.ids(b)),'position_map'));return unit(x+.25*nu)
    # Learned source state evidence from stable actual previous posture
    # windows only, independently from transition training observations.
    geom={s:[] for s in STATES0};raw={s:[] for s in STATES0};lex={s:[] for s in STATES0}
    for p in parts['state_fit']:
        for a,(before,after) in STATES.items():
            r=cache[p,a];geom[before].append(r['geometry']);raw[before].append(r['before'])
            qs=[cue(before,'state_fit',alias) for alias in (False,True)];lex[before].extend(qs);evidence.append(state_source(events[p,a]['source'],str(p),'state_fit',before,r['raw'],qs))
    # Compare numeric state geometry, choose on independent state CAL.
    state_opts=[]
    for mode,protos in [('gravity_dynamic',geom),('raw',raw)]:
        records=[]
        for p in parts['state_cal']:
            for a,(before,after) in STATES.items():
                r=cache[p,a];x=r['geometry'] if mode=='gravity_dynamic' else r['before'];pred,margin,support=classify(x,protos);records.append((margin,support,int(pred==before)))
        th=threshold(records);state_opts.append((0 if th is None else th[2],mode,protos,th))
    _,mode,protos,state_gate=max(state_opts,key=lambda x:x[0])
    records=[]
    for p in parts['state_cal']:
        for a,(before,after) in STATES.items():
            qs=[cue(before,'state_cal',alias) for alias in (False,True)];evidence.append(state_source(events[p,a]['source'],str(p),'state_cal',before,cache[p,a]['raw'],qs))
            for q in qs:
                pred,m,s=classify(q,lex);records.append((m,s,int(pred==before)))
    for word in ('walking','jogging','kneeling','reaching','jumping','folding','bending','dancing'):
        q=unknown(word,'state_cal');pred,m,s=classify(q,lex);records.append((m,s,0));evidence.append(negative_source('authored:'+word,q))
    lex_gate=threshold(records)
    # Per source-context+goal measured conditional residual. Selection on
    # disjoint transition CAL; labels only supply witnessed source roles.
    charts={};chart_cal={}
    for key in GOALS:
        f=[cache[s,a] for s in parts['trans_fit'] for a in STATES if cache[s,a]['pair']==key];c=[cache[s,a] for s in parts['trans_cal'] for a in STATES if cache[s,a]['pair']==key]
        b=np.stack([r['before'] for r in f]);y=np.stack([r['delta'] for r in f]);bc=np.stack([r['before'] for r in c]);yc=np.stack([r['delta'] for r in c]);mu=b.mean(0);mean=y.mean(0);xc=b-mu;yc0=y-mean;opts=[(float(np.mean(relmse(mean,yc))),0.,None)]
        for l in (.1,1.,10.):
            w=xc.T@np.linalg.solve(xc@xc.T+l*np.eye(len(xc)),yc0);z=(bc-mu)@w+mean;opts.append((float(np.mean(relmse(z,yc))),l,w))
        cost,l,w=min(opts,key=lambda x:x[0]);charts[key]=(mu,mean,w);chart_cal[str(key)]=dict(ridge=l,mse=cost,flat_mse=opts[0][0])
    for part,role in (('trans_fit','transition_fit'),('trans_cal','transition_cal')):
        for p in parts[part]:
            for a,(before,after) in STATES.items():
                ev=events[p,a];evidence.append(transition_source(ev['source'],str(p),role,before,after,ev['before'],ev['after']))
    registry=issue_registry(HAPT_SHA,evidence);regpin=registry.digest();owner=build(registry,evidence,256,expected_registry=regpin);op=owner.digest()
    def chart(key,b):
        mu,mean,w=charts[key];return mean if w is None else mean+(b-mu)@w
    held=[];same=[];negatives=[]
    for person in parts['held']:
        for a,(before,after) in STATES.items():
            r=cache[person,a]
            for alias in (False,True):
                held.append((r,cue(after,'held',alias)))
                same.append((r,cue(before,'held',alias)))
            for w in ('walking backward','running fast','kneeling down','jumping up','clapping hands','turning around'):
                negatives.append((r,unknown(w,'held')))
    metrics={}
    for arm in ('target_only','state_only','both_ungated','both_qualified'):
        good=wrong=refused=bad_same=bad_ood=0;err=[];oracle=[];goal_good=state_good=0;wrong_sign=0
        def route(x,q):
            a,am,asup=classify(x,protos);b,bm,bsup=classify(q,lex)
            if arm=='target_only':return next((k for k in charts if k[1]==b),None)
            if arm=='state_only':return next((k for k in charts if k[0]==a),None)
            if arm=='both_qualified' and (not qualify(state_gate,am,asup) or not qualify(lex_gate,bm,bsup)):return None
            return (a,b) if (a,b) in charts else None
        # Same held samples and cues across controls, fixed per alias.
        # Predicted chart is never chosen with held physical effect.
        for r,q in held:
            x=r['geometry'] if mode=='gravity_dynamic' else r['before'];key=route(x,q)
            if key is None:refused+=1;continue
            good+=int(key==r['pair']);wrong+=int(key!=r['pair']);p=chart(key,r['before']);err.append(float(relmse(p,r['delta'])));oracle.append(float(relmse(chart(r['pair'],r['before']),r['delta'])));wrong_sign+=int(p@r['delta']<=0)
        for r,q in same:
            x=r['geometry'] if mode=='gravity_dynamic' else r['before'];bad_same+=int(route(x,q) is not None)
        for r,q in negatives:
            x=r['geometry'] if mode=='gravity_dynamic' else r['before'];bad_ood+=int(route(x,q) is not None)
        metrics[arm]=dict(good=good,wrong=wrong,refused=refused,wrong_sign=wrong_sign,relative_mse=float(np.mean(err)) if err else None,oracle_same_coverage=float(np.mean(oracle)) if oracle else None,invalid_same_state=bad_same,unsupported_goal=bad_ood)
    # Use a private authority for the owner generation. Full resolution
    # at installation; repeated checks compare trusted current pins.
    installed=[]
    authority=GenerationAuthority(owner,registry,expected_owner=op,expected_registry=regpin);pin=authority.pin()
    for r,q in held:
        rec=admit(owner,registry,r['raw'],q,expected_owner=op,expected_registry=regpin)
        if rec is not None:
            assert authority.resolve(rec,r['raw'],q,rec.digest())==rec.field
            installed.append((r,q,rec))
    if not installed:raise ValueError('no strict receipts')
    queries=[]
    for r,q,rec in installed:
        raw2=np.array(r['raw']).copy();raw2[0,0]+=.001;q2=np.array(q).copy();q2[0]+=.001
        queries.extend(((r['raw'],q,rec),(raw2,q,rec),(r['raw'],q2,rec)))
    direct=[];t=time.perf_counter()
    for raw,q,r in queries:
        direct.append(resolve(owner,registry,r,raw,q,expected_owner=op,expected_registry=regpin,expected_receipt=r.digest()) is not None)
    dt=time.perf_counter()-t;fast=[];t=time.perf_counter()
    for raw,q,r in queries:fast.append(authority.check_installed(r,raw,q,installed_pin=pin,expected_receipt=r.digest()))
    ft=time.perf_counter()-t;exact=sum(a==b for a,b in zip(direct,fast))
    # Revoke any previously used transition source through the trusted owner.
    r=installed[0][2];group=next(g for g,d in registry.rows if d in r.proof and g not in owner.global_groups);newpin=authority.revoke(group)
    assert newpin.generation==pin.generation+1
    stale=sum(not authority.check_installed(r,raw,q,installed_pin=pin,expected_receipt=r.digest()) for raw,q,r in queries)
    staleresolve=sum(authority.resolve(r,raw,q,r.digest()) is None for raw,q,r in queries)
    lifecycle=dict(installed=len(installed),queries=len(queries),exact=exact,stale_rejected=stale,stale_full_resolve=staleresolve,direct_s=dt,fast_s=ft,speedup=dt/ft)
    assert n.initial==n.pins();return dict(seed=seed,participants={p:len(ss) for p,ss in parts.items()},state_mode=mode,state_gate=state_gate,lex_gate=lex_gate,charts=chart_cal,lifecycle=lifecycle,held=len(held),same_state=len(same),unsupported=len(negatives),metrics=metrics)
if __name__=='__main__':
    c=argparse.ArgumentParser();c.add_argument('--assets',type=Path,required=True);c.add_argument('--out',type=Path,required=True);a=c.parse_args();events,users=load(a.assets/'hapt'/'hapt.zip');rows=[]
    for seed in (75101,75111,75121):
        n=Native(a.assets,seed);r=run(seed,events,users,n);rows.append(r);print(r,flush=True)
    a.out.write_text(json.dumps(dict(scope='trusted private generation authority, first full resolve then fast installed pin check, exact value/changed-frame/cue and stale generation refusal',source='https://doi.org/10.24432/C54G7M',archive_sha=HAPT_SHA,panels=rows),indent=2,sort_keys=True)+'\n')
