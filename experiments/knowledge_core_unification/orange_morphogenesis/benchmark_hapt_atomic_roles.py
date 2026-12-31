"""M74 lexical state observations grounded separately, then directed role
routing. Held exact state words and independently learned synonyms in
previously unseen combinations/templates/participants.
"""
from pathlib import Path
import argparse,json
import numpy as np
from .benchmark_hapt_effects import load,HAPT_SHA,vector
from .benchmark_scope_operator import Native,NAMES
from .benchmark_hapt_directed_roles import STATES,SYN,FIT,CAL,HELD,metrics
from .directed_role_geometry import fit_role,predict_role
from .atomic_role_binding import train_atomic,predict
def run(seed,events,users,n):
    rng=np.random.default_rng(seed);u=list(rng.permutation(users));parts={'atomic':u[:10],'fit':u[10:18],'cal':u[18:23],'held':u[23:]};names=[x for x in dict.fromkeys(NAMES.split()) if len(n.ids(x))==1];names=list(rng.permutation(names));pools={p:names[i*20:(i+1)*20] for i,p in enumerate(parts)}
    atomic=[];data={p:[] for p in ('fit','cal','held','synonym','seen','synonym_seen','unsupported')}
    for s in parts['atomic']:
        for a,(before,after) in STATES.items():
            e=events[s,a];b=e['before'];q=e['after'];y=np.stack((vector(b,b,256,'boundary_state'),vector(q,b,256,'boundary_state')))
            # Each physical observed state has two author-supplied names.
            # No synonym map in learner; same raw source is not independent twice.
            for word,v in ((before,y[0]),(after,y[1])):
                for phrase in (word,SYN[word]):atomic.append((tuple(n.ids(phrase)),v))
    for part in ('fit','cal','held'):
        templates={'fit':FIT,'cal':CAL,'held':HELD}[part]
        for s in parts[part]:
            for a,(before,after) in STATES.items():
                e=events[s,a];b=e['before'];q=e['after'];y=np.stack((vector(b,b,256,'boundary_state'),vector(q,b,256,'boundary_state')))
                def make(t,aa=before,bb=after):name=rng.choice(pools[part]);return (tuple(n.ids(name+' '+t.format(a=aa,b=bb))),y,int(s),a)
                for t in templates:data[part].append(make(t))
                if part=='held':
                    for t in HELD:data['synonym'].append(make(t,SYN[before],SYN[after]))
                    for t in FIT:
                        data['seen'].append(make(t));data['synonym_seen'].append(make(t,SYN[before],SYN[after]))
    for q in ('walk forward','lift a cup','clap hands','run downstairs','turn around','jump','eat soup','fold clothes'):data['unsupported'].append((tuple(n.ids(q)),None,0,0))
    x=[r[0] for r in data['fit']];y=np.stack([r[1] for r in data['fit']]);cx=[r[0] for r in data['cal']];cy=np.stack([r[1] for r in data['cal']]);ax=[r[0] for r in atomic];ay=np.stack([r[1] for r in atomic]);outcomes={}
    for mode in ('atomic_ordered','atomic_bag','atomic_shuffled','ungrounded_ordered'):
        if mode=='ungrounded_ordered':
            m,v,e,h=fit_role(x,y,cx,cy,seed,'ordered')
            def pred(q):
                p,z,a=predict_role(m,v,q);return p,z,a,np.ones(len(q),bool)
        else:
            m,v,e,h=train_atomic(ax,ay,x,y,cx,cy,seed,'bag' if mode=='atomic_bag' else 'ordered',shuffle=mode=='atomic_shuffled')
            def pred(q):return predict(m,v,q)
        mm={}
        for part in ('held','synonym','seen','synonym_seen'):
            p,z,a,live=pred([r[0] for r in data[part]]);truth=np.stack([r[1] for r in data[part]]);mm[part]=metrics(p,truth);mm[part]['live']=int(sum(live))
        p,z,a,live=pred([r[0] for r in data['unsupported']]);outcomes[mode]=dict(epoch=e,cal_history=h,metrics=mm,unsupported_live=int(sum(live)),unsupported=len(live))
    assert n.initial==n.pins();return dict(seed=seed,participants={p:len(ss) for p,ss in parts.items()},atomic_rows=len(atomic),unique_atomic_state_observations=len(parts['atomic'])*12,unique_fit_events=len(parts['fit'])*6,unique_held_events=len(parts['held'])*6,rows={k:len(v) for k,v in data.items()},outcomes=outcomes)
if __name__=='__main__':
    c=argparse.ArgumentParser();c.add_argument('--assets',type=Path,required=True);c.add_argument('--out',type=Path,required=True);a=c.parse_args();events,users=load(a.assets/'hapt'/'hapt.zip');rows=[]
    for seed in (74101,74111,74121):
        n=Native(a.assets,seed);r=run(seed,events,users,n);rows.append(r);print(r,flush=True)
    a.out.write_text(json.dumps(dict(scope='independent measured atomic state lexical witnesses, learned directed role routing with frozen 64D values; no native inference claims',source='https://doi.org/10.24432/C54G7M',archive_sha=HAPT_SHA,panels=rows),indent=2,sort_keys=True)+'\n')
