"""M49 prospective actual HAPT sensor -> witnessed conditional memory -> numeric
BPE cue + measured before-state, disjoint physical-training and held subjects.
Actual sensor delta is teacher exposure, never answer ID. Annotation phrases
are authored, not recorded speech; real sensor amplitudes retained in output
until the physical experiment's explicitly normalized afferent budget.
"""
import numpy as np
from .benchmark_hapt_effects import vector,HAPT_SHA,PHRASES,OOD
from .conditional_chart import ConditionalOwner
from .conditional_cue import fit
from .cue_intervention import CueObservation
from .witnessed_conditional import issue_registry,acquire_witnessed
from .revision_intervention import Pair
from .intervention_geometry import Observation
from .benchmark_scope_operator import NAMES
from .benchmark_bpe_geometry_acquisition import feature
from .local_dendritic_intervention import unit


def patterns(seed,width,mode,events,users,n):
    rng=np.random.default_rng(seed);users=list(rng.permutation(users));splits={'gf':users[:6],'gc':users[6:11],'lf':users[11:15],'lc':users[15:19],'physical_train':users[19:24],'held':users[24:]};assert len(set(sum(splits.values(),[])))==29
    keys={a:tuple(n.ids(w)) for a,w in PHRASES.items()};cache={}
    for user in users:
        for activity in PHRASES:
            r=events[user,activity];before=r['before'];after=r['after'] if mode=='boundary_state' else r['motion'];cache[user,activity]=(r['source'],vector(before,before,width,mode),vector(after,before,width,mode))
    def raw(part,activity,lex=False):
        rows=[]
        for u in splits[part]:
            g,b,a=cache[u,activity];rows.append(Observation(g,keys[activity],b,a) if lex else Pair(g,b,a))
        return rows
    records=[]
    for a,k in keys.items():
        for part in ('gf','gc','lf','lc'):records.extend((r.group,r.digest(),k) for r in raw(part,a,part.startswith('l')))
    registry=issue_registry(HAPT_SHA,records);owner=ConditionalOwner(width);flat={};statuses={}
    for a,k in keys.items():
        f,c=raw('gf',a),raw('gc',a);lf,lc=raw('lf',a,True),raw('lc',a,True);flat[a]=np.mean([r.delta() for r in f],axis=0);owner,status,novel=acquire_witnessed(owner,registry,f,c,lf,lc,expected_owner=owner.digest(),expected_registry=registry.digest());statuses[a]=status
    pin=owner.digest();known={a for a in PHRASES if any(r.key==keys[a] for r in owner.active_aliases())};info=dict(subjects={k:list(map(int,v)) for k,v in splits.items()},known=sorted(known),status=statuses)
    if not known:return [],[],info
    names=[x for x in dict.fromkeys(NAMES.split()) if len(n.ids(x))==1];names=list(rng.permutation(names));pools={s:names[i*30:(i+1)*30] for i,s in enumerate(('fit','cal','physical_train','held'))};cues={}
    def cue(k,part):
        if k not in cues:cues[k]=np.asarray(feature(n.views(k),'position_map'))
        a,b=rng.choice(pools[part],size=2,replace=False);nu=np.asarray(feature(n.views(n.ids(a)+n.ids(b)),'position_map'));return tuple(map(float,unit(cues[k]+.25*nu)))
    fr=[];cr=[];j=0
    for a in sorted(known):
        for _ in range(4):j+=1;fr.append(CueObservation(f'cue-fit:{j}',cue(keys[a],'fit'),keys[a]));cr.append(CueObservation(f'cue-cal:{j}',cue(keys[a],'cal'),keys[a]))
    for w in OOD[::2]:j+=1;cr.append(CueObservation(f'cue-neg:{j}',cue(tuple(n.ids(w)),'cal'),None))
    router=fit(owner,fr,cr,expected_owner=pin);rp=router.digest();rows={};perm=rng.permutation(width);sign=rng.choice((-1.,1.),size=width)
    for part in ('physical_train','held'):
        rows[part]=[];refused=wrong=0
        for user in splits[part]:
            for a,k in keys.items():
                g,b,t=cache[user,a];q=cue(k,part);p=router.read(owner,q,b,expected_owner=pin,expected_digest=rp)
                if p.vector is None:refused+=1;continue
                if router.numeric.route(q)!=k:wrong+=1;continue
                z=np.asarray(p.vector);truth=np.asarray(t)-np.asarray(b)
                if np.linalg.norm(z)<=1e-8 or np.linalg.norm(truth)<=1e-8:refused+=1;continue
                rows[part].append(dict(subject=int(user),activity=int(a),cue=np.asarray(q),bound=z,flat=flat[a],teacher=truth,sham=z[perm]*sign,aligned=z[perm]*sign))
        info[part]=dict(admitted=len(rows[part]),refused=refused,wrong=wrong,total=len(splits[part])*6)
    info['perm']=perm;info['sign']=sign;info['owner']=owner;info['router']=router
    return rows['physical_train'],rows['held'],info
