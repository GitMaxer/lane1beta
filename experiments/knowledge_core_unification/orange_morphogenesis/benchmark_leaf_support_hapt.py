"""M59 independently physically calibrated numeric child support.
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
from .numeric_leaf_support import threshold,qualify as support_qualify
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
    # Numeric support from observed source pairs, not from held labels.
    supporters={}
    for x,i,y,a,sub in data['gf']:
        if i not in children:j=0
        else:j=int(nearest(x[None,:],children[i]['centers'])[0])
        supporters.setdefault((i,j),[]).append(x)
    def support(x,p):return float(np.max(np.stack(supporters.get((p[0],p[1]),[np.zeros_like(x)]))@x))
    def physical_match(p,i,y):
        if p[0]!=i:return False
        if i not in children:return True
        return int(np.argmin([relmse(v,y) for v in children[i]['fields']]))==p[1]
    calneg=[cue(w,'lc') for w in cal_ood];heldneg=[cue(w,'held') for w in held_ood]
    cal=[(predict(r[0]),r[1]) for r in data['lc']]+[(predict(x),None) for x in calneg]
    old=threshold([(p[3],p[4],int(p[0]==y)) for p,y in cal],min_good=1)
    records=[];local={}
    for x,i,y,a,subject in data['lc']:
        p=predict(x);row=(p[3],support(x,p),int(physical_match(p,i,y)));records.append(row);local.setdefault((p[0],p[1]),[]).append(row)
    for x in calneg:
        p=predict(x);row=(p[3],support(x,p),0);records.append(row);local.setdefault((p[0],p[1]),[]).append(row)
    glob=threshold(records);leaves={key:threshold(v) for key,v in local.items()}
    # Calibration action mapping ONLY for audit, never numeric inference.
    hist={}
    for x,i,y,a,subject in data['lc']:
        p=predict(x);q=(p[0],p[1]);hist.setdefault(q,{});hist[q][a]=hist[q].get(a,0)+1
    audit={q:max(v,key=v.get) for q,v in hist.items()}
    stats={}
    for arm in ('old_root_child','global_physical_support','local_physical_support'):
        def accept(x,p):
            if arm=='old_root_child':return support_qualify(old,p[3],p[4])
            h=glob if arm=='global_physical_support' else leaves.get((p[0],p[1]))
            return support_qualify(h,p[3],support(x,p))
        good=wrong=refused=false=semantic=physical_agreement=child_queries=0;ee=[];base=[]
        for x,i,y,a,subject in data['held']:
            p=predict(x);j,l,v,m,s=p
            if not accept(x,p):refused+=1;continue
            if j==i:good+=1
            else:wrong+=1
            semantic+=int(audit.get((j,l))==a);ee.append(float(relmse(v,y)));base.append(float(relmse(parent[j],y)))
            if j in children:
                child_queries+=1;fields=children[j]['fields'];physical_agreement+=int(np.argmin([relmse(v,y) for v in fields])==l)
        for x in heldneg:false+=int(accept(x,predict(x)))
        stats[arm]=dict(good_root=good,wrong_root=wrong,refused=refused,ood_accept=false,ood=len(heldneg),semantic_correct=semantic,child_queries=child_queries,physical_agreement=physical_agreement,relative_mse=float(np.mean(ee)) if ee else None,root_relative_mse=float(np.mean(base)) if base else None)
    assert n.initial==n.pins();return dict(seed=seed,subjects={k:list(map(int,v)) for k,v in parts.items()},root_view=view,roots=k,children=sum(ch['k'] for ch in children.values()),split_parents=len(children),negative_births=neg_births,diagnostic=diag,held=30,stats=stats,global_cal=glob,local_cal={str(k):v for k,v in leaves.items()})
if __name__=='__main__':
    c=argparse.ArgumentParser();c.add_argument('--assets',type=Path,required=True);c.add_argument('--out',type=Path,required=True);a=c.parse_args();events,users=load(a.assets/'hapt'/'hapt.zip');rows=[]
    for seed in (56101,56111,56121,56131,56141,56151,57101,57111,58101,58111):
        n=Native(a.assets,seed);r=run(seed,events,users,n);rows.append(r);print(r,flush=True)
    a.out.write_text(json.dumps(dict(scope='same blocked-grounded model, independent raw physical agreement calibrated numeric support, same held queries old/global/local',source='https://doi.org/10.24432/C54G7M',archive_sha=HAPT_SHA,assets=ASSETS,panels=rows),indent=2,sort_keys=True)+'\n')
