"""M71 typed human pair prior transfer to directed physical operator semantics.
Trainable 64D metric compared to identity and same-eigenspectrum random
orientation, selected on other people and distinct CAL formulations.
No label in fitting, no action identity in numeric held query.
"""
from pathlib import Path
import argparse,json
import numpy as np
from .benchmark_hapt_effects import load,HAPT_SHA,PHRASES,vector
from .benchmark_scope_operator import Native,ASSETS,NAMES
from .benchmark_bpe_geometry_acquisition import feature
from .local_dendritic_intervention import unit
from .latent_physical_domains import discover,nearest
from .cue_grounded_refinement import relmse
from .grounded_token_geometry import features,matrix
from .sick_semantic_prior import SICK_SHA
from .learned_cue_metric import fit as metric_fit,transform as metric_transform,embed as metric_embed
from hashlib import sha256
from .numeric_leaf_support import threshold,qualify

# Authored paraphrases, not human speech or pretrained semantic labels.
FORMS={
 7:(('sit down from standing','lower yourself into a seat','take a seat while upright','go from standing to sitting'),('move from your feet to a chair','sit from an upright position'),('settle onto a chair','take a seated posture from your feet','lower the body to sitting')),
 8:(('stand up from sitting','rise from the chair','get to your feet from a seat','go from sitting to standing'),('get upright after sitting','leave the seat and stand'),('rise out of the seat','move from a seated posture onto your feet','straighten up from a chair')),
 9:(('lie down from sitting','lower yourself from a seat to lying','recline from sitting','go from sitting to lying'),('move from a seated position to horizontal','lie back after sitting'),('from a chair move to a lying posture','recline the body after being seated','become horizontal starting seated')),
 10:(('sit up from lying','raise yourself into a seat from lying','move from lying to sitting','rise to a seated posture from bed'),('sit upright after lying down','lift the torso to sitting from horizontal'),('from horizontal become seated','raise the upper body into a seated pose','get into sitting after lying')),
 11:(('lie down from standing','lower yourself from your feet to lying','go from standing to lying','recline from an upright stance'),('move from a standing position to horizontal','lie down after standing'),('from your feet become horizontal','lower the body onto the floor from upright','assume a lying pose from standing')),
 12:(('stand up from lying','rise to your feet from bed','go from lying to standing','get upright from a lying posture'),('leave the floor and stand','move from horizontal onto your feet'),('get to your feet after lying','rise from the ground to standing','become upright starting horizontal')),
}
CAL_OOD=('walk forward','jump high','crawl on the floor','turn around','kneel on one knee','lift your arm','sit still','stand motionless','lie still','walk upstairs','run quickly','bend the elbow')
HELD_OOD=('walk backward','hop on one leg','crawl backward','rotate your body','kneel upright','lower your arm','remain seated','stand quietly','stay horizontal','walk downstairs','jog slowly','bend the knee')
def run(seed,events,users,n,prior_path):
    rng=np.random.default_rng(seed);u=list(rng.permutation(users));parts={'fit':u[:12],'cal':u[12:19],'held':u[19:]};cache={}
    for s in u:
        for a in PHRASES:
            r=events[s,a];b=r['before'];q=r['after'];t=r['motion'];delta=np.asarray(vector(q,b,256,'boundary_state'))-np.asarray(vector(b,b,256,'boundary_state'));motion=np.asarray(vector(t,b,256,'relative_motion'))-np.asarray(vector(b,b,256,'relative_motion'));cache[s,a]={'delta':delta,'motion':motion}
    rows={p:[(int(s),a) for s in ss for a in PHRASES] for p,ss in parts.items()}
    for v in rows.values():rng.shuffle(v)
    def views(part):return {name:np.stack([cache[s,a][name] for s,a in rows[part]]) for name in ('delta','motion')}
    model,_=discover(views('fit'),views('cal'),seed);_,view,k,centers,center,scale,_,_=model
    def root(s,a):return int(nearest(((cache[s,a][view]-center)/scale)[None,:],centers)[0])
    names=[x for x in dict.fromkeys(NAMES.split()) if len(n.ids(x))==1];names=list(rng.permutation(names));pools={p:names[i*20:(i+1)*20] for i,p in enumerate(('fit','cal','held'))};memo={}
    id_to_piece={v:k for k,v in n.t._worker_bpe_state()[0].items()}
    def cue(words,part):
        a,b=rng.choice(pools[part],size=2,replace=False);ids=tuple(n.ids(a+' '+words+' '+b))
        return ids
    data={p:[] for p in parts};frozen=[]
    for p in parts:
        ix={'fit':0,'cal':1,'held':2}[p];person_order={int(s):j for j,s in enumerate(parts[p])}
        for s,a in rows[p]:
            words=FORMS[a][ix][person_order[s]%len(FORMS[a][ix])]
            data[p].append((cue(words,p),cache[s,a]['delta'],root(s,a),a))
            if p=='held':frozen.append((cue(FORMS[a][0][person_order[s]%4],p),cache[s,a]['delta'],root(s,a),a))
    neg_cal=[cue(w,'cal') for w in CAL_OOD];neg_held=[cue(w,'held') for w in HELD_OOD]
    y=np.stack([r[1] for r in data['fit']]);rr=np.array([r[2] for r in data['fit']]);labels=np.array([r[3] for r in data['fit']]);root_means={i:y[rr==i].mean(0) for i in np.unique(rr)}
    train=[r[0] for r in data['fit']];all_cues=set(train+[r[0] for p in ('cal','held') for r in data[p]]+[r[0] for r in frozen]+neg_cal+neg_held)
    native={q:unit(feature(n.views(q),'position_map')) for q in all_cues}
    prior=np.load(prior_path,allow_pickle=False)
    if str(prior['source'])!=SICK_SHA:raise ValueError('licensed corpus prior pin')
    vocab={tuple(json.loads(key)):i for i,key in enumerate(prior['keys'])};w=prior['weights'];assert w.shape==(len(vocab),64)
    order=sorted(all_cues);xx=matrix([features(q,id_to_piece,'composed') for q in order],vocab);raw=xx@w;related=np.stack([unit(v) for v in raw[:,:32]]);congruent=np.stack([unit(v) for v in raw[:,32:]]);zz=np.c_[related,congruent]/np.sqrt(2);pre=dict(zip(order,zz));tx=np.stack([pre[q] for q in train])
    random=rng.normal(size=w.shape)/8.;zr=np.stack([unit(v) for v in xx@random])
    candidates={'native':[(None,native)],'typed_content':[(None,dict(zip(order,np.c_[related,np.zeros_like(related)])))],'typed_congruence':[(None,dict(zip(order,np.c_[np.zeros_like(congruent),congruent])))],'typed_equal':[(None,pre)],'typed_random':[(None,dict(zip(order,zr)))],'typed_grounded_metric':[]}
    for l in (.1,1.):
        c,e,b=metric_fit(tx,y,l)
        for a in (.10,.25,.5):
            mat=metric_transform(c,e,b,a);emb=metric_embed(zz,c,mat);candidates['typed_grounded_metric'].append(((l,a),dict(zip(order,emb))))
    def predictor(emb):
        f=np.stack([emb[q] for q in train])
        def pred(q):
            sim=f@emb[q];ix=np.argsort(sim)[::-1][:3];j=int(rr[ix[0]])
            weights=np.exp((sim[ix]-sim[ix[0]])*5);v=np.average(y[ix],axis=0,weights=weights)
            other=max((float(sim[t]) for t in range(len(sim)) if rr[t]!=j),default=-1.)
            return j,int(labels[ix[0]]),v,float(sim[ix[0]]-other),float(sim[ix[0]])
        return pred
    result={}
    for arm,opts in candidates.items():
        scores=[]
        for l,emb in opts:
            pred=predictor(emb);loss=np.mean([float(relmse(pred(q)[2],v))+.25*(pred(q)[0]!=i) for q,v,i,_ in data['cal']]);scores.append((float(loss),l,emb))
        loss,l,emb=min(scores,key=lambda v:v[0]);pred=predictor(emb)
        records=[]
        for q,v,i,_ in data['cal']:
            j,_,p,margin,support=pred(q);ok=j==i and relmse(p,v)<=1.05*relmse(root_means[j],v);records.append((margin,support,int(ok)))
        for q in neg_cal:*_,margin,support=pred(q);records.append((margin,support,0))
        gate=threshold(records);metrics={}
        for name,hold in [('unseen_form',data['held']),('seen_form',frozen)]:
            for gated in (False,True):
                correct=wrong=refused=action=inverse=0;err=[]
                for q,v,i,t in hold:
                    j,tag,p,margin,support=pred(q)
                    if gated and not qualify(gate,margin,support):refused+=1;continue
                    correct+=int(j==i);wrong+=int(j!=i);action+=int(tag==t);inverse+=int(tag=={7:8,8:7,9:10,10:9,11:12,12:11}[t]);err.append(float(relmse(p,v)))
                false=sum(qualify(gate,*pred(q)[-2:]) for q in neg_held) if gated else len(neg_held)
                metrics[name+('_gated' if gated else '')]=dict(correct_root=correct,wrong_root=wrong,refused=refused,action_audit=action,inverse_errors=inverse,physical_mse=float(np.mean(err)) if err else None,unsupported=int(false),unsupported_total=len(neg_held))
        result[arm]=dict(hyperparameter=l,cal_loss=loss,gate=gate,metrics=metrics)
    assert n.initial==n.pins();return dict(seed=seed,participants={p:len(ss) for p,ss in parts.items()},root_view=view,roots=k,held=len(data['held']),prior_sha=sha256(prior_path.read_bytes()).hexdigest(),results=result)
if __name__=='__main__':
    c=argparse.ArgumentParser();c.add_argument('--assets',type=Path,required=True);c.add_argument('--out',type=Path,required=True);c.add_argument('--prior-dir',type=Path,required=True);a=c.parse_args();events,users=load(a.assets/'hapt'/'hapt.zip');rows=[]
    for seed in (64101,64111,64121,64131,64141,64151):
        n=Native(a.assets,seed);r=run(seed,events,users,n,a.prior_dir/f'sick_typed_{70101 if seed%20==1 else 70111}.npz');rows.append(r);print(r,flush=True)
    a.out.write_text(json.dumps(dict(scope='external typed 32+32 semantic pair prior transfer to directed HAPT physical retrieval with held formulations, inverse error audit',prior_source_sha=SICK_SHA,prior_license='CC BY-NC-SA 3.0',source='https://doi.org/10.24432/C54G7M',archive_sha=HAPT_SHA,panels=rows),indent=2,sort_keys=True)+'\n')
