"""M42 actual raw inertial transition events from UCI HAPT (CC BY 4.0).
Observed action annotation groups acquisition; no label inside raw Pair, no
claim of autonomous language discovery. Participant-disjoint geometry FIT/CAL,
lexical FIT/CAL, held. Each event is used once per split. Authored BPE phrases
are labels, not recorded speech. Dataset stays outside repo; only aggregates.
"""
from pathlib import Path
import argparse,json,zipfile
from hashlib import sha256
import numpy as np
from .revision_intervention import Owner,Pair
from .orthogonal_revision import OrthogonalOwner
from .local_chart_revision import LocalChartOwner
from .intervention_geometry import Observation
from .cue_intervention import CueObservation
from .cue_support import fit_support
from .benchmark_scope_operator import Native,ASSETS,NAMES
from .benchmark_bpe_geometry_acquisition import feature
from .local_dendritic_intervention import unit

HAPT_SHA='4ac4ae064227c07045a99551876b54d204837e995e298b6488559e209b3deb09'
PHRASES={7:'sit down from standing',8:'stand up from sitting',9:'lie down from sitting',10:'sit up from lying',11:'lie down from standing',12:'stand up from lying'}
BEFORE={7:5,8:4,9:4,10:6,11:5,12:6}
OOD=('walk forward','walk upstairs','walk downstairs','jump','turn around','run fast')


def load(path):
    if sha256(path.read_bytes()).hexdigest()!=HAPT_SHA:raise ValueError('HAPT archive pin mismatch')
    events={};cache={}
    with zipfile.ZipFile(path) as z:
        a=np.loadtxt(z.open('RawData/labels.txt'),dtype=int)
        for ix,row in enumerate(a):
            exp,user,activity,start,end=map(int,row)
            if activity not in PHRASES or (user,activity) in events or ix==0:continue
            prev=a[ix-1]
            if prev[0]!=exp or prev[2]!=BEFORE[activity] or prev[4]!=start-1 or prev[4]-prev[3]+1<64:continue
            if exp not in cache:
                acc=np.loadtxt(z.open(f'RawData/acc_exp{exp:02d}_user{user:02d}.txt'));gyro=np.loadtxt(z.open(f'RawData/gyro_exp{exp:02d}_user{user:02d}.txt'))
                if acc.shape!=gyro.shape or acc.shape[1]!=3:raise ValueError('sensor pair shape')
                cache[exp]=np.concatenate((acc,gyro),axis=1)
            sig=cache[exp]
            if start<=64 or end+64>len(sig) or end<=start:continue
            before=sig[start-1-64:start-1];motion=sig[start-1:end];after=sig[end:end+64]
            if not all(np.isfinite(v).all() for v in (before,motion,after)):raise ValueError('nonfinite sensor')
            events[user,activity]=dict(source=f'exp{exp:02d}:user{user:02d}:samples{start}-{end}',before=before.copy(),motion=motion.copy(),after=after.copy())
    users=sorted({u for u,k in events if all((u,j) in events for j in PHRASES)});return events,users


def channel(x,baseline,mode):
    acc=x[:,:3];gyro=x[:,3:]/2.
    if mode!='relative_motion':return np.concatenate((acc,gyro),axis=1)
    grav=unit(baseline[:,:3].mean(axis=0));a=acc@grav;g=gyro@grav;an=np.linalg.norm(acc,axis=1);gn=np.linalg.norm(gyro,axis=1)
    # Gravity-frame projection and rotation-invariant tangential norm; finite
    # differences are sensor measurements, not labels. Gyro scale fixed 2 rad/s.
    jerk=np.r_[0.,np.linalg.norm(np.diff(acc,axis=0),axis=1)]
    return np.column_stack((a,np.sqrt(np.maximum(an*an-a*a,0.)),g,np.sqrt(np.maximum(gn*gn-g*g,0.)),an,jerk))


def vector(x,baseline,width,mode):
    signal=channel(x,baseline,mode);n=width//6;origin=np.linspace(0,1,len(signal));target=np.linspace(0,1,n);v=np.stack([np.interp(target,origin,signal[:,j]) for j in range(6)],axis=1).ravel();return tuple(map(float,np.pad(v,(0,width-len(v)))/np.sqrt(n)))


def run(seed,width,mode,events,users,n):
    rng=np.random.default_rng(seed);users=list(rng.permutation(users));assert len(users)>=29
    splits={'gf':users[:8],'gc':users[8:16],'lf':users[16:20],'lc':users[20:24],'held':users[24:]};assert len(set(sum(splits.values(),[])))==len(users)
    keys={a:tuple(n.ids(w)) for a,w in PHRASES.items()};cache={}
    for user in users:
        for activity in PHRASES:
            r=events[user,activity];before=r['before'];after=r['after'] if mode=='boundary_state' else r['motion'];cache[user,activity]=(r['source'],vector(before,before,width,mode),vector(after,before,width,mode))
    def raw(part,activity,lex=False):
        rows=[]
        for u in splits[part]:
            g,b,a=cache[u,activity];rows.append(Observation(g,keys[activity],b,a) if lex else Pair(g,b,a))
        return rows
    models={'m22':Owner(width),'residual':OrthogonalOwner(width),'local':LocalChartOwner(width)};flat={};stages={k:[] for k in models};physical_geometry={}
    for a in PHRASES:
        f,c=raw('gf',a),raw('gc',a);lf,lc=raw('lf',a,True),raw('lc',a,True)
        fx=np.asarray([r.delta() for r in f]);cx=np.asarray([r.delta() for r in c]);mean=fx.mean(0);cal=cx.mean(0)
        physical_geometry[a]=dict(fit_norm=float(np.linalg.norm(mean)),cal_norm=float(np.linalg.norm(cal)),fit_cal_cos=float(mean@cal/max(np.linalg.norm(mean)*np.linalg.norm(cal),1e-12)),fit_individual_cos=float(np.mean([v@mean/max(np.linalg.norm(v)*np.linalg.norm(mean),1e-12) for v in fx])))
        # Equal lexical source mean baseline uses only the same declared LF data;
        # extra pooled mean uses all FIT sources but no calibration/held.
        flat[a]=np.mean([r.delta() for r in lf],axis=0)
        for name,o in list(models.items()):
            o=o.acquire(f,c,expected_digest=o.digest());o=o.bind(keys[a],lf,lc,expected_digest=o.digest());models[name]=o;stages[name].append(len(o.active_atoms() if name=='residual' else o.active_axes()))
    held=[(a,np.array(cache[u,a][2])-np.array(cache[u,a][1])) for u in splits['held'] for a in PHRASES]
    def score(p,t):
        error=float(np.linalg.norm(p-t)/max(np.linalg.norm(t),1e-12));cos=float(p@t/max(np.linalg.norm(p)*np.linalg.norm(t),1e-12));return error,cos
    def aggregate(rows):
        if not rows:return dict(count=0,relative_error=None,cosine=None,qualified_shape=0)
        return dict(count=len(rows),relative_error=float(np.mean([x[0] for x in rows])),cosine=float(np.mean([x[1] for x in rows])),qualified_shape=sum(int(e<=.5 and c>=.75) for e,c in rows))
    flatstats=aggregate([score(flat[a],t) for a,t in held]);means=np.stack([unit(flat[a]) for a in PHRASES]);labels=list(PHRASES);classification=sum(labels[int(np.argmax(means@unit(t)))]==a for a,t in held)
    names=[x for x in dict.fromkeys(NAMES.split()) if len(n.ids(x))==1];names=list(rng.permutation(names));pools={s:names[i*30:(i+1)*30] for i,s in enumerate(('fit','cal','held'))};features={}
    def cue(k,part):
        if k not in features:features[k]=np.asarray(feature(n.views(k),'position_map'))
        a,b=rng.choice(pools[part],size=2,replace=False);nu=np.asarray(feature(n.views(n.ids(a)+n.ids(b)),'position_map'));return tuple(map(float,unit(features[k]+.25*nu)))
    stats={}
    for name,o in models.items():
        pin=o.digest();known={k for k in PHRASES if o.predict((keys[k],),expected_digest=pin).vector is not None};scores=[];fs=[];categorical=0
        for a,t in held:
            p=o.predict((keys[a],),expected_digest=pin)
            if p.vector is None:continue
            scores.append(score(np.asarray(p.vector),t));fs.append(score(flat[a],t))
        if known:
            options=sorted(known);preds=np.stack([unit(o.predict((keys[a],),expected_digest=pin).vector) for a in options]);categorical=sum(options[int(np.argmax(preds@unit(t)))]==a for a,t in held if a in known)
            fr=[];cr=[];j=0
            for a in known:
                for _ in range(4):j+=1;fr.append(CueObservation(f'cue-fit:{j}',cue(keys[a],'fit'),keys[a]));cr.append(CueObservation(f'cue-cal:{j}',cue(keys[a],'cal'),keys[a]))
            for w in OOD[::2]:j+=1;cr.append(CueObservation(f'cue-neg:{j}',cue(tuple(n.ids(w)),'cal'),None))
            router=fit_support(o,fr,cr,expected_owner=pin);rp=router.digest();cue_correct=cue_wrong=cue_refused=0
            for a in PHRASES:
                for _ in range(4):
                    q=cue(keys[a],'held');p=router.read(o,(q,),expected_owner=pin,expected_digest=rp)
                    if p.vector is None:cue_refused+=1
                    elif router.route(q)==keys[a]:cue_correct+=1
                    else:cue_wrong+=1
            false=sum(router.read(o,(cue(tuple(n.ids(w)),'held'),),expected_owner=pin,expected_digest=rp).vector is not None for w in OOD[1::2] for _ in range(4))
        else:cue_correct=cue_wrong=false=0;cue_refused=24
        stats[name]=dict(axes=stages[name],known_actions=sorted(known),held=aggregate(scores),flat_same_gate=aggregate(fs),sensor_classification_correct=int(categorical),numeric_cue_correct=cue_correct,numeric_cue_wrong=cue_wrong,numeric_cue_refused=cue_refused,ood_accept=false)
    return dict(seed=seed,width=width,mode=mode,split_subjects={k:list(map(int,v)) for k,v in splits.items()},held_count=len(held),physical_geometry=physical_geometry,flat=flatstats,flat_sensor_classification_correct=int(classification),models=stats)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--hapt',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();events,users=load(a.hapt);print('participants',len(users),'selected events',len(users)*6,flush=True);rows=[]
    for seed in (42101,42109,42121):
        n=Native(a.assets,seed)
        for width in (256,512):
            for mode in ('boundary_state','raw_motion','relative_motion'):
                r=run(seed,width,mode,events,users,n);rows.append(r);print(r,flush=True)
        assert n.initial==n.pins()
    a.out.write_text(json.dumps(dict(scope='real raw HAPT accelerometer+gyro sensor transitions, participant-disjoint source roles, authored native BPE cues',source='https://doi.org/10.24432/C54G7M',license='CC BY 4.0',archive_sha=HAPT_SHA,assets=ASSETS,participants=len(users),events=len(users)*6,panels=rows),indent=2,sort_keys=True)+'\n')
