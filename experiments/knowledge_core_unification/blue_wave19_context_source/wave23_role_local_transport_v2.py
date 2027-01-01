"""Role-local 64D knowledge transport: independent role blocks and optional
antisymmetric bridge, rather than a single entangled role vector. Source-only
projections and per-role diagnostic readouts fit on historical TRAIN rows,
not teacher token IDs, not production SLL. Exact locality by construction.
"""
import argparse,json,itertools
from pathlib import Path
from hashlib import sha256
import numpy as np
from .wave23_actual_path_geometry import require,sha,fit,unit
from .wave23_walsh_path import parameters,walsh_d

def projection(X,d,mode,rng):
    if mode=='pca':
        _,_,V=np.linalg.svd(X,full_matrices=True);P=V[:d].T
    elif mode=='random':P=np.linalg.qr(rng.normal(size=(64,64)))[0][:,:d]
    else:raise ValueError('unknown fit-only projection')
    require(np.max(np.abs(P.T@P-np.eye(d)))<1e-10,'orthonormal local projection')
    return P

def transport(a,b,P,Q,params,d):
    require(d in (8,12,16,24,32),'declared role allocation')
    a=unit(a);b=unit(b);A=unit(a@P);B=unit(b@Q);r=64-2*d
    if not r:return np.r_[A,B]/np.sqrt(2.)
    w=walsh_d(a,b,params[3][0])[:r-1];n=float(np.linalg.norm(w))
    # A same physical row yields a zero interaction, not a fabricated path.
    # Reserve its norm as neutral unused bridge while keeping A/B exact.
    if n<=1e-10:w=np.r_[np.zeros(r-1),1.]
    else:w=np.r_[np.sqrt(.75)*w/n,.5]
    z=np.r_[np.sqrt(.4)*A,np.sqrt(.4)*B,np.sqrt(.2)*w]
    require(abs(np.linalg.norm(z)-1)<1e-10,'unit role+bridge carrier');return z

def audit(data,seed):
    B=data['repair_bank'];tab={int(k):np.asarray(v,float)for k,v in B['bank'].items()};states={}
    for i,w in B['witnesses'].items():
        i=int(i)
        if i not in tab:continue
        require(sha(tab[i])==w['pole_sha'],'actual source qualified historical row');states[i]=int(w['state'])
    K=4;group={j:sorted(i for i,s in states.items()if s==j)for j in range(K)}
    require(min(map(len,group.values()))>=5,'disjoint row support');rng=np.random.default_rng(seed);F=[];C=[];H={}
    for j in range(K):
        ix=rng.permutation(group[j]).tolist();F+=ix[:3];C+=ix[3:4];H[j]=ix[4:]
    require(len(set(F+C+[i for r in H.values()for i in r]))==len(tab),'exact distinct physical roster')
    pars=parameters(seed+421);X=np.stack([unit(tab[i])for i in F]);Y=np.eye(K)[[states[i]for i in F]];cy=np.asarray([states[i]for i in C])
    details=[{tuple(r['key']):r for r in S}for S in data['source']['details']]
    keys1=[k for k in details[0]if k[2]==1];keys2=[k for k in details[0]if k[2]==2]
    inv=[(a,b)for a in keys1 for b in keys2]+[(b,a)for a in keys1 for b in keys2]
    def route(k,M):
        s=details[M][k]['source_label'];rows=H[s];return rows[int(sha256(f'{seed}:{k}'.encode()).hexdigest()[:16],16)%len(rows)]
    out=dict(seed=seed,native_owner=data['seed'],physical_splits=dict(fit=F,cal=C,held=H),arms={})
    for mode,d in itertools.product(('pca','random'),(8,12,16,24,32)):
        P=projection(X,d,mode,rng);Q=projection(X,d,mode,rng);scale=1/np.sqrt(2.)if d==32 else np.sqrt(.4)
        scores=[];Ws=[]
        for V in(P,Q):
            def enc(ids):return np.stack([scale*unit(unit(tab[i])@V)for i in ids])
            A,Ca=enc(F),enc(C);cand=[]
            for reg in(.001,.01,.1,1.):
                W=fit(A,Y,reg);pred=(np.c_[Ca,np.ones(len(Ca))]@W).argmax(1);cand.append((int((pred==cy).sum()),-reg,W))
            win=max(cand,key=lambda q:q[:2]);Ws.append(win[2]);scores.append(win[0])
        S=[]
        for m in range(3):
            rows=[]
            for a,b in inv:
                i,j=route(a,m),route(b,m);z=transport(tab[i],tab[j],P,Q,pars,d)
                labels=(details[m][a]['held_label'],details[m][b]['held_label']);src=(details[m][a]['source_label'],details[m][b]['source_label'])
                pred=(int((np.r_[z[:d],1.]@Ws[0]).argmax()),int((np.r_[z[d:2*d],1.]@Ws[1]).argmax()))
                rows.append(dict(keys=(a,b),rows=(i,j),source_states=src,truth=labels,pred=pred,block_hash=(sha(z[:d]),sha(z[d:2*d])),carrier_sha=sha(z),same_donor=i==j))
            S.append(rows)
        same=old_correct=ret=changed=changed_correct=0;preserved=0;factual_n=factual_old=factual_ret=source_missed=0
        for a,b in zip(S[0],S[1],strict=True):
            for j in range(2):
                if a['source_states'][j]==b['source_states'][j]:
                    same+=1
                    require(a['rows'][j]==b['rows'][j]and a['block_hash'][j]==b['block_hash'][j]and a['pred'][j]==b['pred'][j],'strict role-local decoded preservation')
                    preserved+=1
                    if a['truth'][j]==b['truth'][j]:
                        factual_n+=1
                        if a['pred'][j]==a['truth'][j]:factual_old+=1;factual_ret+=b['pred'][j]==b['truth'][j]
                    else:source_missed+=1
                    if a['pred'][j]==a['truth'][j]:
                        old_correct+=1;ret+=b['pred'][j]==b['truth'][j]
                else:changed+=1;changed_correct+=b['pred'][j]==b['truth'][j]
        restored=sum(a['carrier_sha']==b['carrier_sha']and a['pred']==b['pred']for a,b in zip(S[0],S[2],strict=True));require(restored==len(inv),'exact M2 restore')
        out['arms'][mode+str(d)]=dict(role_dim=d,bridge_dim=64-2*d,parameters=2*(d+1)*K,cal=scores,stable_block_exact=preserved,stable_n=same,stable_before_correct=old_correct,stable_retained=ret,factual_stable_n=factual_n,factual_old_correct=factual_old,factual_retained=factual_ret,source_missed_change=source_missed,changed_operands=changed,changed_correct=changed_correct,restored_path_exact=restored,M=[dict(n=len(rows),joint_correct=sum(r['pred']==r['truth']for r in rows),same_donor=sum(r['same_donor']for r in rows),source_upper=sum(r['source_states']==r['truth']for r in rows))for rows in S])
        # Choose smallest role capacity maintaining both CAL class accuracies.
    for mode in ('pca','random'):
        candidates=[(key,v)for key,v in out['arms'].items()if key.startswith(mode)]
        best=max(sum(v['cal'])for _,v in candidates)
        chosen=min((v for _,v in candidates if sum(v['cal'])==best),key=lambda q:q['role_dim'])
        out.setdefault('adaptive',{})[mode]=chosen['role_dim']
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--receipts',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    d=json.loads(a.receipts.read_text());a.out.write_text(json.dumps([audit(d,s)for s in(11991,11993,11997,12001)],indent=2,allow_nan=False))
