"""M58 block-permutation qualified cue-grounded children, stronger unknown gate.
Numeric cue proposes children; independent measured raw CAL qualifies
physical benefit. Matched shuffled FIT effect pairing is negative control.
Held queries numeric cue only; actual held raw effects never enter routing.
"""
from pathlib import Path
import argparse,json
import numpy as np
from .benchmark_hapt_effects import load,HAPT_SHA,PHRASES,OOD,vector
from .benchmark_sensor_state_geometry import feature as state_feature
from .benchmark_scope_operator import Native,ASSETS,NAMES
from .benchmark_bpe_geometry_acquisition import feature
from .local_dendritic_intervention import unit
from .latent_physical_domains import discover,nearest
from .cue_grounded_refinement import refine,relmse
from .blocked_child_permutation import qualify
def run(seed,events,users,n):
    rng=np.random.default_rng(seed);u=list(rng.permutation(users));parts={'gf':u[:8],'gc':u[8:14],'refcal':u[14:18],'lf':u[18:21],'lc':u[21:24],'held':u[24:]}
    cache={}
    for s in u:
        for a in PHRASES:
            r=events[s,a];b=r['before'];q=r['after'];t=r['motion'];g0=state_feature(b,'gravity_dynamic');g1=state_feature(q,'gravity_dynamic');d=np.asarray(vector(t,b,256,'relative_motion'))-np.asarray(vector(b,b,256,'relative_motion'));delta=np.asarray(vector(q,b,256,'boundary_state'))-np.asarray(vector(b,b,256,'boundary_state'));cache[s,a]=dict(gravity=np.r_[g0,g1],delta=delta,motion=d,joint=np.r_[g0,g1,unit(d)])
    def rows(part):
        z=[(int(s),a) for s in parts[part] for a in PHRASES];rng.shuffle(z);return z
    rs={p:rows(p) for p in parts};views=lambda p:{name:np.stack([cache[s,a][name] for s,a in rs[p]]) for name in ('gravity','delta','motion','joint')}
    model,_=discover(views('gf'),views('gc'),seed);score,view,k,centers,center,scale,sil,st=model
    def root(s,a):return int(nearest(((cache[s,a][view]-center)/scale)[None,:],centers)[0])
    names=[x for x in dict.fromkeys(NAMES.split()) if len(n.ids(x))==1];names=list(rng.permutation(names));pools={s:names[i*20:(i+1)*20] for i,s in enumerate(('gf','refcal','lf','lc','held'))};cues={}
    def cue(words,part):
        key=tuple(n.ids(words))
        if key not in cues:cues[key]=np.asarray(feature(n.views(key),'position_map'))
        a,b=rng.choice(pools[part],size=2,replace=False);nu=np.asarray(feature(n.views(n.ids(a)+n.ids(b)),'position_map'))
        return unit(cues[key]+.25*nu)
    data={p:[(cue(PHRASES[a],p),root(s,a),cache[s,a]['delta'],a,int(s)) for s,a in rs[p]] for p in ('gf','refcal','lf','lc','held')}
    children={};parent={};diag={};neg_births=0
    for i in range(k):
        f=[r for r in data['gf'] if r[1]==i];g=[r for r in data['refcal'] if r[1]==i]
        x=np.stack([r[0] for r in f]);y=np.stack([r[2] for r in f]);q=np.stack([r[0] for r in g]) if g else np.empty((0,x.shape[1]));z=np.stack([r[2] for r in g]) if g else np.empty((0,y.shape[1]))
        m,ch,opts,pnull,distinct=qualify(x,y,q,z,[r[4] for r in f],seed+i*100);parent[i]=m
        # Same cue clusters and effect counts; randomly mismatched FIT pairs.
        _,negative,_=refine(x,y[rng.permutation(len(y))],q,z,seed+i*100);neg_births+=int(negative is not None)
        if ch is not None:children[i]=ch
        diag[i]=dict(birth=None if ch is None else ch['k'],options=opts,negative_birth=negative is not None,pnull=pnull,distinct_permutations=distinct)
    root_proto=[];valid=[]
    for i in range(k):
        f=[r[0] for r in data['lf'] if r[1]==i]
        if f:valid.append(i);root_proto.append(unit(np.mean(f,axis=0)))
    root_proto=np.stack(root_proto)
    def predict(x):
        sim=root_proto@x;ix=np.argsort(sim)[::-1];i=valid[int(ix[0])];margin=float(sim[ix[0]]-sim[ix[1]]) if len(ix)>1 else 0.;s=float(sim[ix[0]])
        if i not in children:return i,0,parent[i],margin,s
        ch=children[i];j=int(nearest(x[None,:],ch['centers'])[0]);cs=np.stack([unit(v) for v in ch['centers']])@x;other=max(cs[t] for t in range(len(cs)) if t!=j);return i,j,ch['fields'][j],min(margin,float(cs[j]-other)),min(s,float(cs[j]))
    # Root route threshold independent CAL and novel cues; child grounding
    # was independently tested in refcal, no class label in gate.
    cal_ood=OOD[::2]+('stand still','sit still','bend the knees','raise an arm','lower the head','take a step','lean forward','roll over','climb a ladder','open the door','pick up a ball','jump sideways','walk slowly','run uphill','turn left','lift a box','kneel down','stretch the back','move the chair','lie on your side','shake the hand','crawl forward','reach upward','squat briefly','rest quietly','step backward','hold a pose')
    held_ood=OOD[1::2]+('standing motionless','sitting quietly','bend the elbow','raise both hands','look down','take two steps','lean backward','roll onto the back','descend a ladder','close the window','throw a ball','hop sideways','walk quickly','run downhill','turn right','carry a bag','kneel upright','stretch the legs','move a table','lie face down','shake the head','crawl backward','reach downward','squat deeply','pause in place','step forward','balance on one leg')
    cal=[(predict(r[0]),r[1]) for r in data['lc']]+[(predict(cue(w,'lc')),None) for w in cal_ood]
    opts=[]
    for mn in np.r_[0.,[np.nextafter(v[0][3],np.inf) for v in cal]]:
        for sn in np.r_[-1.,[np.nextafter(v[0][4],np.inf) for v in cal]]:
            good=sum(p[0]==y and p[3]>=mn and p[4]>=sn for p,y in cal);bad=sum(p[0]!=y and p[3]>=mn and p[4]>=sn for p,y in cal)
            if bad==0:opts.append((good,-float(mn),-float(sn)))
    _,mn,sn=max(opts);mn,sn=-mn,-sn
    # Independently map predicted cue leaf to observed action for audit only.
    hist={}
    for x,i,y,a,subject in data['lc']:
        p=predict(x);q=(p[0],p[1]);hist.setdefault(q,{});hist[q][a]=hist[q].get(a,0)+1
    audit={q:max(v,key=v.get) for q,v in hist.items()}
    good=wrong=refused=false=semantic=physical_agreement=child_queries=0;ee=[];base=[]
    for x,i,y,a,subject in data['held']:
        j,l,p,m,s=predict(x)
        if m<mn or s<sn:refused+=1;continue
        if j==i:good+=1
        else:wrong+=1
        semantic+=int(audit.get((j,l))==a);ee.append(float(relmse(p,y)));base.append(float(relmse(parent[j],y)))
        if j in children:
            child_queries+=1;fields=children[j]['fields'];physical_agreement+=int(np.argmin([relmse(v,y) for v in fields])==l)
    for w in held_ood:
        *_,m,s=predict(cue(w,'held'));false+=int(m>=mn and s>=sn)
    assert n.initial==n.pins();return dict(seed=seed,subjects={k:list(map(int,v)) for k,v in parts.items()},root_view=view,roots=k,children=sum(ch['k'] for ch in children.values()),split_parents=len(children),negative_births=neg_births,diagnostic=diag,held=30,good_root=good,wrong_root=wrong,refused=refused,ood_accept=false,ood=len(held_ood),semantic_correct=semantic,child_queries=child_queries,physical_agreement=physical_agreement,relative_mse=float(np.mean(ee)) if ee else None,root_relative_mse=float(np.mean(base)) if base else None)
if __name__=='__main__':
    c=argparse.ArgumentParser();c.add_argument('--assets',type=Path,required=True);c.add_argument('--out',type=Path,required=True);a=c.parse_args();events,users=load(a.assets/'hapt'/'hapt.zip');rows=[]
    for seed in (56101,56111,56121,56131,56141,56151,57101,57111,58101,58111):
        n=Native(a.assets,seed);r=run(seed,events,users,n);rows.append(r);print(r,flush=True)
    a.out.write_text(json.dumps(dict(scope='unlabelled roots, cue child independent raw CAL + participant-block maximum-over-K null, stronger lexical unsupported negatives',source='https://doi.org/10.24432/C54G7M',archive_sha=HAPT_SHA,assets=ASSETS,panels=rows),indent=2,sort_keys=True)+'\n')
