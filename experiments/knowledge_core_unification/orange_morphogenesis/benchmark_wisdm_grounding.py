"""M63 real independent WISDM groundable activity signature, not causal
effect. Numeric BPE cue proposes local children. Independent physical
CAL1 blocked null and frozen additional participant CAL2.
"""
from pathlib import Path
import argparse,json
import numpy as np
from .wisdm_sensor_geometry import PHRASES,WISDM_SHA
from .benchmark_wisdm_physical_views import read_cache
from .benchmark_scope_operator import Native,ASSETS,NAMES
from .benchmark_bpe_geometry_acquisition import feature
from .local_dendritic_intervention import unit
from .latent_physical_domains import discover,nearest
from .blocked_child_permutation import qualify
from .independent_child_confirmation import confirm
from .cue_grounded_refinement import relmse
from .numeric_leaf_support import threshold,qualify as support_qualify

def run(seed,cache,users,n):
    rng=np.random.default_rng(seed);u=list(rng.permutation(users));sizes=np.asarray([12,8,7,7,5,5,7])*len(u)/51;counts=np.floor(sizes).astype(int);counts[np.argsort(-(sizes-counts))[:len(u)-sum(counts)]]+=1
    if min(counts)<3:raise ValueError('too few participant roles')
    keys=('gf','gc','cal1','cal2','lf','lc','held');parts=dict(zip(keys,np.split(u,np.cumsum(counts)[:-1])))
    rs={p:[(int(s),a) for s in ss for a in PHRASES] for p,ss in parts.items()}
    for rows in rs.values():rng.shuffle(rows)
    def views(part):return {name:np.stack([cache[s,a][name][0] for s,a in rs[part]]) for name in ('temporal','signature','orientation')}
    model,_=discover(views('gf'),views('gc'),seed);score,view,k,centers,center,scale,sil,st=model
    def root(s,a,w=0):return int(nearest(((cache[s,a][view][w]-center)/scale)[None,:],centers)[0])
    names=[x for x in dict.fromkeys(NAMES.split()) if len(n.ids(x))==1];names=list(rng.permutation(names));pools={p:names[i*16:(i+1)*16] for i,p in enumerate(keys) if p!='gc'};memo={}
    def cue(words,part):
        key=tuple(n.ids(words))
        if key not in memo:memo[key]=np.asarray(feature(n.views(key),'position_map'))
        a,b=rng.choice(pools[part],size=2,replace=False);nu=np.asarray(feature(n.views(n.ids(a)+n.ids(b)),'position_map'))
        return unit(memo[key]+.25*nu)
    data={p:[(cue(PHRASES[a],p),root(s,a),cache[s,a]['signature'][0],a,s) for s,a in rs[p]] for p in keys if p!='gc'}
    single={};dual={};parents={};diagnostic=[]
    def arrays(rows,xwidth=64):
        if not rows:return np.empty((0,xwidth)),np.empty((0,256))
        return np.stack([r[0] for r in rows]),np.stack([r[2] for r in rows])
    for i in range(k):
        f=[r for r in data['gf'] if r[1]==i];g=[r for r in data['cal1'] if r[1]==i];h=[r for r in data['cal2'] if r[1]==i]
        x,y=arrays(f);q,z=arrays(g);q2,z2=arrays(h)
        parent,ch,options,pnull,_=qualify(x,y,q,z,[r[4] for r in f],seed+i*100);parents[i]=parent
        cc,cdiag=confirm(parent,ch,q2,z2)
        if ch is not None:single[i]=ch
        if cc is not None:dual[i]=cc
        # Independently mismatched FIT control, same two CAL cohorts.
        perm=rng.permutation(len(y));pn,bn,_,npv,_=qualify(x,y[perm],q,z,[r[4] for r in f],seed+i*100);cn,nd=confirm(pn,bn,q2,z2)
        diagnostic.append(dict(root=i,single=None if ch is None else ch['k'],dual=None if cc is None else cc['k'],pnull=pnull,confirmation=cdiag,negative_single=bn is not None,negative_dual=cn is not None))
    valid=[];route=[]
    for i in range(k):
        f=[r[0] for r in data['lf'] if r[1]==i]
        if f:valid.append(i);route.append(unit(np.mean(f,axis=0)))
    route=np.stack(route)
    cal_ood=('lying down','standing on one leg','playing guitar','skiing downhill','washing dishes','reading quietly','sweeping floor','throwing frisbee','riding a bicycle','swimming laps','pushing a cart','folding a paper plane','opening a window','jumping jacks','shaking a bottle','putting on a coat','bending the knees','turning head','holding a bag','cutting vegetables')
    held_ood=('resting on a bed','balancing on one foot','playing piano','skating on ice','washing hands','reading aloud','vacuuming carpet','throwing a spear','cycling uphill','diving into water','pulling a suitcase','unfolding a map','closing a door','jumping sideways','stirring a drink','putting on shoes','bending the elbow','turning around','carrying a backpack','peeling fruit')
    # Unsupported authored requests, not measured physical OOD. Never treat
    # lexical refusal as proof about unseen real-world actions.
    calneg=[cue(w,'lc') for w in cal_ood];heldneg=[cue(w,'held') for w in held_ood]
    metrics={}
    for arm,children in (('root',{}),('single',single),('dual',dual)):
        def predict(x):
            sim=route@x;ix=np.argsort(sim)[::-1];i=valid[int(ix[0])];margin=float(sim[ix[0]]-sim[ix[1]]) if len(ix)>1 else 0.
            if i not in children:return i,0,parents[i],margin
            ch=children[i];j=int(nearest(x[None,:],ch['centers'])[0]);cs=np.stack([unit(v) for v in ch['centers']])@x;return i,j,ch['fields'][j],min(margin,float(cs[j]-max(cs[t] for t in range(len(cs)) if t!=j)))
        supporters={}
        for x,i,y,a,s in data['gf']:
            j=int(nearest(x[None,:],children[i]['centers'])[0]) if i in children else 0
            supporters.setdefault((i,j),[]).append(x)
        def support(x,p):return float(np.max(np.stack(supporters.get((p[0],p[1]),[np.zeros_like(x)]))@x))
        def match(p,i,y):return p[0]==i and (i not in children or int(np.argmin([relmse(v,y) for v in children[i]['fields']]))==p[1])
        records=[];hist={}
        for x,i,y,a,s in data['lc']:
            p=predict(x);records.append((p[3],support(x,p),int(match(p,i,y))));hist.setdefault((p[0],p[1]),{});hist[p[0],p[1]][a]=hist[p[0],p[1]].get(a,0)+1
        for x in calneg:p=predict(x);records.append((p[3],support(x,p),0))
        gate=threshold(records);audit={k:max(v,key=v.get) for k,v in hist.items()}
        for mode in ('unqualified','qualified'):
            good=wrong=refused=false=semantic= physical0=physical1=child=0;err0=[];err1=[];root0=[];root1=[]
            for x,i,y,a,s in data['held']:
                p=predict(x)
                if mode=='qualified' and not support_qualify(gate,p[3],support(x,p)):refused+=1;continue
                if p[0]==i:good+=1
                else:wrong+=1
                semantic+=int(audit.get((p[0],p[1]))==a)
                y1=cache[s,a]['signature'][1];err0.append(float(relmse(p[2],y)));err1.append(float(relmse(p[2],y1)));root0.append(float(relmse(parents[p[0]],y)));root1.append(float(relmse(parents[p[0]],y1)))
                if p[0] in children:
                    child+=1;physical0+=int(match(p,i,y));physical1+=int(match(p,root(s,a,1),y1))
            for x in heldneg:p=predict(x);false+=int(mode=='unqualified' or support_qualify(gate,p[3],support(x,p)))
            metrics[arm+'_'+mode]=dict(good_root=good,wrong_root=wrong,refused=refused,unsupported_accept=false,unsupported=len(heldneg),semantic=semantic,child_queries=child,physical0=physical0,physical1=physical1,relative_mse0=float(np.mean(err0)) if err0 else None,relative_mse1=float(np.mean(err1)) if err1 else None,root_mse0=float(np.mean(root0)) if root0 else None,root_mse1=float(np.mean(root1)) if root1 else None)
    assert n.initial==n.pins();return dict(seed=seed,participants={p:len(ss) for p,ss in parts.items()},root_view=view,roots=k,single_parents=len(single),dual_parents=len(dual),single_children=sum(x['k'] for x in single.values()),dual_children=sum(x['k'] for x in dual.values()),held=len(data['held']),diagnostic=diagnostic,metrics=metrics)
if __name__=='__main__':
    c=argparse.ArgumentParser();c.add_argument('--assets',type=Path,required=True);c.add_argument('--cache',type=Path,required=True);c.add_argument('--out',type=Path,required=True);a=c.parse_args();cache,users=read_cache(a.cache);rows=[]
    for seed in (63101,63111,63121):
        n=Native(a.assets,seed);r=run(seed,cache,users,n);rows.append(r);print(r,flush=True)
    a.out.write_text(json.dumps(dict(scope='independent WISDM measured motion signature paired numeric BPE cues, frozen two physical participant CAL cohorts, no causal intervention or biometric model',source='https://doi.org/10.24432/C5HK59',archive_sha=WISDM_SHA,complete_participants=len(users),panels=rows),indent=2,sort_keys=True)+'\n')
