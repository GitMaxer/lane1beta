"""M203 prefix-stable geometric expansion of shared mutable M.\nOld numerical cue coordinate slices remain identical, new slices appended\nwith zero weights. Update in joint nullspace of all prior observed cues;\nold weights may morph, but physically measured old field responses do not.\n"""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from .benchmark_kit_motion_caption import rows,encode
from .benchmark_kit_signed_operators import effect,features
from .benchmark_scope_operator import Native
from .local_dendritic_intervention import unit

def run(seed,rs,cache):
    groups=sorted({r['group'] for r in rs});rng=np.random.default_rng(seed);groups=list(rng.permutation(groups));nf=int(.5*len(groups));ns=int(.25*len(groups));sets=[set(groups[:nf]),set(groups[nf:nf+ns]),set(groups[nf+ns:])]
    split={k:[i for i,r in enumerate(rs) if r['group'] in g] for k,g in zip(('base','new','external'),sets)}
    fi,su,he=(split[k] for k in ('base','new','external'));Y=np.stack([effect(r) for r in rs]);scale=np.maximum(Y[fi].std(0),[.35,.35,np.pi/4]);Y=Y/scale
    caps={i:[q for q in r['captions'] if q in cache] for i,r in enumerate(rs)}
    old=[(i,q) for i in fi for q in caps[i]];support=[(i,caps[i][0]) for i in su if caps[i]];alternate=[(i,q) for i in su for q in caps[i][1:]];external=[(i,q) for i in he for q in caps[i]]
    if min(map(len,(old,support,alternate,external)))<8:return dict(seed=seed,qualified=False)
    vv=sorted({v for i,q in old+support for v in features(q,'context_sparse')});vi={v:i for i,v in enumerate(vv)};df=np.zeros(len(vv))
    for i,q in old:
        for t in set(features(q,'context_sparse')):df[vi[t]]+=1
    idf=np.log((len(old)+1)/(df+1))+1
    H=np.stack([np.random.default_rng((seed+int(hashlib.sha256(t.encode()).hexdigest()[:16],16))%(2**63)).integers(0,2,size=3072,dtype=np.int8)*2-1 for t in vv])
    texts=sorted({q for i,q in old+support+alternate+external})
    # Deterministic sparse random index sum into shared nested field.
    # Cache actual projected source vectors, not raw text or goal labels.
    raw={}
    for q in texts:
        v=np.zeros(len(vi))
        for t in features(q,'context_sparse'):
            if t in vi:v[vi[t]]+=1
        raw[q]=(v*idf)@H
    def cue(q,off,width):
        z=raw[q][off:off+width];return unit(z) if np.linalg.norm(z)>1e-12 else np.zeros(width)
    def matrix(rows,widths):
        starts=np.cumsum([0]+widths[:-1]);return np.stack([np.concatenate([cue(q,int(o),w) for o,w in zip(starts,widths)]) for i,q in rows])
    def projection(past,new,widths):
        A=matrix(past,widths);B=matrix(new,widths);_,s,V=np.linalg.svd(A,full_matrices=False)
        rank=int(np.sum(s>max(A.shape)*np.finfo(float).eps*max(1.,s[0])));Q=V[:rank].T;P=B-(B@Q)@Q.T
        ve=np.sum(P*P,axis=1)/np.maximum(np.sum(B*B,axis=1),1e-12);effective=int(np.sum(np.linalg.svd(P,compute_uv=False)>1e-9))
        return P,Q,rank,float(np.mean(ve)),effective
    def qualifies(p,width,n):
        P,Q,rank,energy,effective=p
        return width-rank>=min(8,n) and energy>=.1 and effective>=min(8,n)
    def score(p,rows):
        target=Y[[i for i,q in rows]];return float(np.mean((p-target)**2))
    order=list(rng.permutation(len(support)));waves=[[support[int(i)] for i in v] for v in np.array_split(order,4)]
    wt=np.sqrt([1/len(caps[i]) for i,q in old]);data={}
    for mode,widths in [('fixed256',[256]),('fixed512_prefix',[256,256]),('adaptive_joint',[256])]:
        A=matrix(old,widths);Aw=A*wt[:,None];W=np.linalg.solve(Aw.T@Aw+.2*np.eye(sum(widths)),Aw.T@(Y[[i for i,q in old]]*wt[:,None]))
        past=list(old);records=[]
        for wave,new in enumerate(waves):
            before=matrix(past,widths)@W;b=matrix(new,widths)@W;target=Y[[i for i,q in new]];proj=projection(past,new,widths);grew=False;attempts=[]
            if mode=='adaptive_joint' and not qualifies(proj,sum(widths),len(new)):
                for nw in (128,256,512):
                    if sum(widths)+nw>H.shape[1]:continue
                    cand=projection(past,new,widths+[nw]);attempts.append((nw,sum(widths)+nw-cand[2],cand[3],cand[4]))
                    if qualifies(cand,sum(widths)+nw,len(new)):
                        oldcue=matrix(past,widths);widths.append(nw);W=np.concatenate((W,np.zeros((nw,3))),axis=0)
                        assert np.array_equal(oldcue,matrix(past,widths)[:,:oldcue.shape[1]])
                        assert np.max(abs(matrix(past,widths)@W-before))<1e-12
                        proj=cand;grew=True;break
            P,Q,rank,energy,eff=proj
            R=target-b;upd=P.T@np.linalg.solve(P@P.T+.2*np.eye(len(P)),R)
            if sum(widths)-rank==0:upd=np.zeros_like(W)
            W+=upd;after=matrix(past,widths)@W;err=float(np.max(abs(before-after)))
            assert err<1e-8
            records.append(dict(wave=wave,grew=grew,total_width=sum(widths),widths=widths.copy(),rank=rank,free=sum(widths)-rank,projected_energy=energy,effective_new_rank=eff,attempts=attempts,protected=len(past),old_delta=err,new_before=score(b,new),new_after=score(matrix(new,widths)@W,new),alternate_mse=score(matrix(alternate,widths)@W,alternate),external_mse=score(matrix(external,widths)@W,external)))
            past+=new
        data[mode]=dict(waves=records)
    return dict(seed=seed,qualified=True,counts={k:len(v) for k,v in split.items()},caption_counts=dict(old=len(old),support=len(support),alternate=len(alternate),external=len(external)),modes=data)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--limit',type=int);a=p.parse_args()
    rs,manifest=rows(a.assets,a.limit);native=Native(a.assets,186101);cache=encode(native,rs,186101);panels=[]
    for seed in (200101,200111,200121,200131,200141,200151):
        v=run(seed,rs,cache);panels.append(v);print(seed,{m:[(z['total_width'],z['new_before'],z['new_after']) for z in rr['waves']] for m,rr in v.get('modes',{}).items()},flush=True)
    a.out.write_text(json.dumps(dict(scope='prefix-stable adaptive joint geometric expansion, complete prior observed response span protected; no held outcomes in capacity selection',source='https://doi.org/10.1089/big.2016.0028',manifest=manifest,panels=panels,complete=True),indent=2,sort_keys=True)+'\n')
