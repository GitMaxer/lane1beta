"""M139 physical reversal atlas and reciprocal cue regularization.
Independent participant/template split; actual reciprocal recordings
provide TRAIN even/odd relation. No class IDs in lexical predictor.
Unknown synonyms remain separate, not assumed learned.
"""
import argparse,json
from pathlib import Path
import numpy as np
from .benchmark_hapt_effects import load,HAPT_SHA,PHRASES
from .benchmark_sensor_state_geometry import feature as state_feature
from .benchmark_hapt_directed_roles import STATES,SYN,FIT,CAL,HELD
from .benchmark_scope_operator import Native,ASSETS,NAMES
from .benchmark_bpe_geometry_acquisition import feature
from .reversal_physical_embedding import pair,fit_parity,choose_parity
from .paired_physical_embedding import nearest
from .reciprocal_cue_geometry import wedge_feature,fit,predict
from .local_dendritic_intervention import unit
INVERSE={7:8,8:7,9:10,10:9,11:12,12:11}

def run(seed,ev,users,n):
    rng=np.random.default_rng(seed);u=list(map(int,rng.permutation(users)));parts={'fit':u[:12],'cal':u[12:20],'held':u[20:]}
    def pack(part):
        rows=[(p,a) for p in parts[part] for a in PHRASES];z=[]
        for i,j in ((0,32),(32,64)):
            z.append(np.stack([pair(state_feature(ev[r]['before'][i:j],'gravity_dynamic'),state_feature(ev[r]['after'][i:j],'gravity_dynamic')) for r in rows]))
        return rows,z[0],z[1],np.asarray([p for p,a in rows])
    f,x,y,gf=pack('fit');c,a,b,gc=pack('cal');h,u,v,gh=pack('held')
    physical=fit_parity(x,y,gf,seed);best=choose_parity(physical,x,y,a,b,gc,seed,paired=True)
    if best is None:return dict(seed=seed,qualified=False)
    _,d,k,centers,_,_=best;maps={}
    for part,rows,z0,z1 in (('fit',f,x,y),('cal',c,a,b),('held',h,u,v)):
        p=physical.transform(z0,d);q=physical.transform(z1,d);l=nearest(p,centers);r=nearest(q,centers)
        maps[part]={row:((p[i]+q[i])*.5,int(l[i]),bool(l[i]==r[i])) for i,row in enumerate(rows)}
    names=[z for z in dict.fromkeys(NAMES.split()) if len(n.ids(z))==1];names=list(rng.permutation(names));pools={p:names[i*20:(i+1)*20] for i,p in enumerate(parts)}
    data={p:[] for p in ('fit','cal','held','synonym','seen')};pairs={p:[] for p in data}
    for part,people in parts.items():
        modes=[(part,{'fit':FIT,'cal':CAL,'held':HELD}[part],False)] if part!='held' else [('held',HELD,False),('synonym',HELD,True),('seen',FIT,False)]
        for label,templates,syn in modes:
            for person in people:
                for t in templates:
                    name=rng.choice(pools[part]);idx={}
                    for code,(s,e) in STATES.items():
                        text=name+' '+t.format(a=SYN[s] if syn else s,b=SYN[e] if syn else e)
                        target,dom,stable=maps[part][person,code];idx[code]=len(data[label]);data[label].append(dict(ids=tuple(n.ids(text)),target=target,domain=dom,stable=stable,person=int(person),code=code))
                    for code in (7,9,11):pairs[label].append((idx[code],idx[INVERSE[code]]))
    def features(row,mode):
        a=n.views(row['ids'])
        if mode=='native':return np.asarray(feature(a,'position_map'))
        bag=unit(np.sum([unit(x) for x in a],axis=0))
        if mode=='bag':return bag
        return unit(bag+.7*wedge_feature(a,seed=139))
    result={}
    for mode in ('native','bag','wedge'):
        X={p:np.stack([features(r,mode) for r in data[p]]) for p in data};Y={p:np.stack([r['target'] for r in data[p]]) for p in data}
        def metrics(z,part):
            yy=Y[part];m=z.shape[1]//2;odd=z[:,m:];truth=yy[:,m:];cos=np.sum(odd*truth,1)/np.maximum(np.linalg.norm(odd,axis=1)*np.linalg.norm(truth,axis=1),1e-12);lab=nearest(z,centers);correct=sum(r['stable'] and int(lab[i])==r['domain'] for i,r in enumerate(data[part]));idx=np.asarray(pairs[part]);reverse_correct=float(np.mean(lab[idx[:,1]]==(lab[idx[:,0]]+k//2)%k))
            return dict(mse=float(np.mean((z-yy)**2)),odd_mse=float(np.mean((odd-truth)**2)),positive_direction=int(np.sum(cos>0)),mean_odd_cosine=float(np.mean(cos)),cluster_correct=correct,stable=sum(r['stable'] for r in data[part]),total=len(z),predicted_reciprocal_match=reverse_correct)
        for policy in ('free','reciprocal'):
            opts=[]
            for ridge in (.01,.1,1.,10.):
                for beta in ((0.,) if policy=='free' else (.1,1.,10.)):
                    w=fit(X['fit'],Y['fit'],pairs['fit'],ridge=ridge,beta=beta);p=predict(w,X['cal']);m=metrics(p,'cal');opts.append((m['mse']+m['odd_mse'],ridge,beta,w))
            _,ridge,beta,w=min(opts,key=lambda x:x[0]);result[mode+'_'+policy]=dict(ridge=ridge,beta=beta,metrics={p:metrics(predict(w,X[p]),p) for p in ('cal','held','synonym','seen')})
    assert n.initial==n.pins();return dict(seed=seed,qualified=True,d=d,k=k,participants={p:len(v) for p,v in parts.items()},results=result)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();ev,users=load(a.assets/'hapt'/'hapt.zip');out=[]
    for seed in (136101,136111,136121):
        z=run(seed,ev,users,Native(a.assets,seed));out.append(z);print(z,flush=True)
        a.out.write_text(json.dumps(dict(scope='measured reciprocal physical atlas, native single-cue conditional even/odd role regularization, actual source-paired TRAIN utterances and held templates/synonyms',source='https://doi.org/10.24432/C54G7M',archive_sha=HAPT_SHA,assets=ASSETS,panels=out,complete=len(out)==3),indent=2,sort_keys=True)+'\n')
