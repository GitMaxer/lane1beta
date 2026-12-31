"""M125 source-paired cue grounding to discovered physical domains.
FIT/CAL participants disjoint from HELD; activity names are authored
cooccurring phrases, only observed physical cluster is training target.
No held phrase family used in fit. Audit exact, anchor and synonym
transfer separately; unsupported lexical requests measured separately.
"""
import argparse,json
from pathlib import Path
import numpy as np
from .wisdm_sensor_geometry import PHRASES,WISDM_SHA
from .benchmark_wisdm_physical_views import read_cache
from .paired_physical_embedding import fit_embedding,choose_clusters,nearest
from .benchmark_scope_operator import Native,ASSETS
from .benchmark_bpe_geometry_acquisition import feature
from .local_dendritic_intervention import unit

# Three FIT surface forms, two CAL forms, two held forms (anchor, synonym).
# Cooccurrence authored here; no recorded speech or semantic teacher.
FORMS={
'A':('walking forward','walk ahead','walking along','walk straight ahead','travel on foot','keep walking onward','amble down the path'),
'B':('jogging along','jog slowly','go jogging','jog around outside','run at an easy pace','continue jogging steadily','trot briskly onward'),
'C':('walking on stairs','walk up stairs','climb the stairs','walk down a staircase','ascend steps','walking along the stairway','mount a flight of steps'),
'D':('sitting still','sit quietly','remain seated','sit motionless','rest in a chair','keep sitting calmly','take a seat without moving'),
'E':('standing still','stand upright','remain standing','stand without moving','stay on your feet','keep standing upright','hold an erect posture'),
'F':('typing on a keyboard','type letters','typing at a computer','type a message','press computer keys','keep typing at the keyboard','enter text with keystrokes'),
'G':('brushing teeth','brush your teeth','using a toothbrush','brush the teeth','clean your mouth with a brush','keep brushing the teeth','perform oral hygiene'),
'H':('eating soup','eat some soup','spooning soup','eat soup from a bowl','sip broth from a spoon','continue eating the soup','consume liquid stew'),
'I':('eating chips','eat potato chips','snacking on chips','eat crispy chips','munch crisps','continue eating chips','crunch salty snacks'),
'J':('eating pasta','eat some pasta','eating noodles','eat pasta with a fork','consume cooked noodles','continue eating pasta','have a plate of spaghetti'),
'K':('drinking from a cup','drink from the cup','drinking water','drink a beverage','sip from a mug','keep drinking from the cup','take gulps of liquid'),
'L':('eating a sandwich','eat a sandwich','biting a sandwich','eat the sandwich','have bread with filling','continue eating a sandwich','consume a filled roll'),
'M':('kicking a ball','kick the ball','kicking a football','kick a ball forward','strike a ball with the foot','keep kicking the ball','propel a sphere using your foot'),
'O':('catching a ball','catch the ball','catching a thrown ball','catch a flying ball','receive a tossed ball','keep catching the ball','intercept a thrown sphere'),
'P':('dribbling a ball','dribble the ball','bouncing a basketball','dribble a basketball','bounce the ball repeatedly','keep dribbling the ball','repeatedly tap a sphere against the floor'),
'Q':('writing by hand','write a note','writing with a pen','write on paper','form letters with a pen','keep writing by hand','inscribe words manually'),
'R':('clapping hands','clap your hands','clapping palms','clap the hands together','applaud loudly','keep clapping hands','strike your palms together'),
'S':('folding clothes','fold the clothes','folding a shirt','fold laundry','arrange garments into folds','keep folding clothing','crease garments into neat stacks')
}
CAL_BAD=('swimming laps','playing a guitar','washing dishes','reading quietly','sweeping floor','throwing frisbee','riding a bicycle','pushing a cart','opening a window','jumping jacks','cutting vegetables','lying down')
HELD_BAD=('diving underwater','playing a piano','washing hands','reading aloud','vacuuming carpet','throwing a spear','cycling uphill','pulling a suitcase','closing a door','jumping sideways','peeling fruit','resting on a bed')

def gate(records):
    a=np.asarray(records,float);m,s,y=a.T;best=None
    for mn in np.r_[0.,[np.nextafter(v,np.inf) for v in np.unique(m)]]:
        active=m>=mn;bad=active&(y==0);sn=float(np.nextafter(s[bad].max(),np.inf)) if np.any(bad) else -1.
        good=int(np.sum(active&(s>=sn)&(y==1)))
        if good>=2:
            key=(good,-float(mn),-sn)
            if best is None or key>best[0]:best=(key,(float(mn),sn,good))
    return None if best is None else best[1]

def run(seed,cache,users,n):
    rng=np.random.default_rng(seed);u=list(map(int,rng.permutation(users)));parts={'fit':u[:16],'cal':u[16:27],'held':u[27:]}
    def pack(part):
        rows=[(p,a) for p in parts[part] for a in PHRASES];rng.shuffle(rows)
        x,y=(np.stack([cache[p,a]['signature'][w] for p,a in rows]) for w in (0,1))
        return rows,x,y,np.asarray([p for p,a in rows])
    f,fx,fy,gf=pack('fit');c,cx,cy,gc=pack('cal');h,hx,hy,gh=pack('held')
    physical=fit_embedding(fx,fy,gf,'pair',seed=seed);_,d,k,centers,_,_=choose_clusters(physical,fx,fy,cx,cy,gc,seed)
    features={};tokens={}
    for phrase in [x for v in FORMS.values() for x in v]+list(CAL_BAD)+list(HELD_BAD):
        ids=tuple(n.ids(phrase));tokens[phrase]=set(ids);features[phrase]=np.asarray(feature(n.views(ids),'position_map'))
    data={}
    for part,rows,x,y in (('fit',f,fx,fy),('cal',c,cx,cy),('held',h,hx,hy)):
        a=physical.transform(x,d);b=physical.transform(y,d);lab0=nearest(a,centers);lab1=nearest(b,centers);data[part]=[(code,(a[i]+b[i])*.5,int(lab0[i]),bool(lab0[i]==lab1[i])) for i,(p,code) in enumerate(rows)]
    fit_rows=[(phrase,z,k0) for code,z,k0,stable in data['fit'] if stable for phrase in FORMS[code][:3]]
    X=np.stack([features[p] for p,z,k0 in fit_rows]);Z=np.stack([z for p,z,k0 in fit_rows]);Y=np.asarray([k0 for p,z,k0 in fit_rows]);mu=X.mean(0);mz=Z.mean(0);xc=X-mu
    # Fixed independent CAL selection by physical embedding squared error.
    cal_rows=[(p,z,k0,stable) for code,z,k0,stable in data['cal'] for p in FORMS[code][3:5]]
    stable_cal=[r for r in cal_rows if r[3]]
    opts=[]
    for ridge in (.01,.1,1.,10.):
        w=np.linalg.solve(xc.T@xc+ridge*np.eye(64),xc.T@(Z-mz))
        err=float(np.mean([np.mean(((features[p]-mu)@w+mz-z)**2) for p,z,k0,stable in stable_cal]))
        opts.append((err,ridge,w))
    _,ridge,W=min(opts,key=lambda z:z[0])
    unique=sorted(set(p for p,z,k0 in fit_rows))
    proto=np.stack([np.mean([z for p,z,k0 in fit_rows if p==q],axis=0) for q in unique]);P=np.stack([features[p] for p in unique])
    def predict(p,mode):
        x=features[p]
        if mode=='ridge':v=(x-mu)@W+mz;support=float(np.max(P@x))
        elif mode=='cosine':
            sim=P@x;v=proto[int(np.argmax(sim))];support=float(sim.max())
        else:
            sim=np.asarray([len(tokens[p]&tokens[q])/max(len(tokens[p]|tokens[q]),1) for q in unique]);v=proto[int(np.argmax(sim))];support=float(sim.max())
        dist=np.sum((centers-v)**2,axis=1);ix=np.argsort(dist);margin=float((dist[ix[1]]-dist[ix[0]])/max(float(dist[ix[1]]),1e-12))
        return int(ix[0]),margin,support
    results={}
    for mode in ('ridge','cosine','token'):
        rec=[]
        for p,z,k0,stable in cal_rows:
            pred,m,s=predict(p,mode);rec.append((m,s,int(stable and pred==k0)))
        for p in CAL_BAD:
            _,m,s=predict(p,mode);rec.append((m,s,0))
        th=gate(rec);modes={}
        for name,ix in (('seen',0),('anchor',5),('synonym',6)):
            good=wrong=refused=all_good=all_total=0;overlap=[]
            for code,z,k0,stable in data['held']:
                p=FORMS[code][ix];pred,m,s=predict(p,mode);ok=bool(stable and pred==k0);all_good+=int(ok);all_total+=1
                overlap.append(max(len(tokens[p]&tokens[q])/max(len(tokens[p]|tokens[q]),1) for q in FORMS[code][:3]))
                if th is None or m<th[0] or s<th[1]:refused+=1
                elif ok:good+=1
                else:wrong+=1
            modes[name]=dict(total=all_total,unqualified_good=all_good,qualified_good=good,qualified_wrong=wrong,refused=refused,mean_same_action_token_overlap=float(np.mean(overlap)))
        false=0
        for p in HELD_BAD:
            _,m,s=predict(p,mode);false+=int(th is not None and m>=th[0] and s>=th[1])
        results[mode]=dict(cal_gate=th,held_unsupported_accept=false,held_unsupported=len(HELD_BAD),modes=modes)
    assert n.initial==n.pins();return dict(seed=seed,dim=d,k=k,ridge=ridge,participants={k:len(v) for k,v in parts.items()},stable_pairs={p:sum(v[3] for v in z) for p,z in data.items()},total_pairs={p:len(z) for p,z in data.items()},results=results)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--resume',action='store_true');a=p.parse_args();cache,users=read_cache(a.assets/'wisdm'/'views.npz');out=json.loads(a.out.read_text()).get('panels',[]) if a.resume and a.out.exists() else []
    for seed in (124101,124111,124121):
        if any(v['seed']==seed for v in out):continue
        z=run(seed,cache,users,Native(a.assets,seed));out.append(z);print(z,flush=True)
        a.out.write_text(json.dumps(dict(scope='paired physically discovered domains, authored cue cooccurrence, source/phrase-disjoint CAL and HELD; no language autonomy claim',source='https://doi.org/10.24432/C5HK59',archive_sha=WISDM_SHA,assets=ASSETS,panels=out,complete=len(out)==3),indent=2,sort_keys=True)+'\n')
