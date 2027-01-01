"""Actual source revision M0->M1->M2 on two roles, fixed detached path probe.
No native claim. Single-row source-state donor selection is independent of
the other role and current target. Exact address collision is a real refusal,
not randomized away. Source state and independent held outcome are separate."""
import argparse,json,itertools
from pathlib import Path
from hashlib import sha256
import numpy as np
from .wave23_actual_path_geometry import require,sha,fit
from .wave23_walsh_path import parameters,carrier

def audit(d,seed):
    B=d['repair_bank'];tab={int(k):np.asarray(v,float)for k,v in B['bank'].items()};states={}
    for i,w in B['witnesses'].items():
        i=int(i)
        if i not in tab:continue
        require(sha(tab[i])==w['pole_sha'],'actual historical physical row')
        states[i]=int(w['state'])
    K=4;group={j:sorted(i for i,s in states.items()if s==j)for j in range(K)}
    require(min(map(len,group.values()))>=5,'disjoint physical source states')
    rng=np.random.default_rng(seed);F=[];C=[];H={}
    for j in range(K):
        ix=rng.permutation(group[j]).tolist();F+=ix[:3];C+=ix[3:4];H[j]=ix[4:]
    require(len(set(F+C+[i for r in H.values()for i in r]))==len(tab),'physical disjointness')
    P=parameters(seed+421)
    train=list(itertools.permutations(F,2));cal=list(itertools.permutations(C,2))
    target=lambda ps:np.array([(states[i],states[j])for i,j in ps])
    y=target(train);Y=np.concatenate([np.eye(K)[y[:,0]],np.eye(K)[y[:,1]]],axis=1)
    cy=target(cal);details=[{tuple(r['key']):r for r in s}for s in d['source']['details']]
    keys1=[k for k in details[0]if k[2]==1];keys2=[k for k in details[0]if k[2]==2]
    inv=[(a,b)for a in keys1 for b in keys2]+[(b,a)for a in keys1 for b in keys2]
    def route(k,M):
        s=details[M][k]['source_label'];rows=H[s]
        # Independent literal typed key -> existing observed source state
        # row. No pair-dependent collision resolution or expected output.
        return rows[int(sha256(f'{seed}:{k}'.encode()).hexdigest()[:16],16)%len(rows)]
    out=dict(seed=seed,native_owner=d['seed'],source_pins=d['source']['source_pins'],pairs=len(inv),arms={},physical_splits=dict(fit=F,cal=C,held=H))
    for mode in ('weighted','wedge','walsh_wedge1','role_block'):
        enc=lambda ps:np.stack([carrier(tab[i],tab[j],mode,P,.22)for i,j in ps])
        x,xc=enc(train),enc(cal);candidates=[]
        for reg in(.001,.01,.1,1.):
            W=fit(x,Y,reg);scores=np.concatenate([xc,np.ones((len(xc),1))],axis=1)@W;pred=np.stack([scores[:,:K].argmax(1),scores[:,K:].argmax(1)],axis=1)
            candidates.append((int(np.all(pred==cy,axis=1).sum()),-reg,W))
        win=max(candidates,key=lambda v:v[:2]);M=[]
        for m in range(3):
            rows=[]
            for a,b in inv:
                i,j=route(a,m),route(b,m);truth=(details[m][a]['held_label'],details[m][b]['held_label']);src=(details[m][a]['source_label'],details[m][b]['source_label'])
                if i==j:
                    rows.append(dict(keys=(a,b),rows=(i,j),truth=truth,source_states=src,pred=None,carrier_sha=None,refused=True));continue
                q=carrier(tab[i],tab[j],mode,P,.22);v=np.r_[q,1.]@win[2];pred=(int(v[:K].argmax()),int(v[K:].argmax()))
                rows.append(dict(keys=(a,b),rows=(i,j),truth=truth,source_states=src,pred=pred,carrier_sha=sha(q),refused=False))
            M.append(rows)
        sums=[]
        for rows in M:
            sums.append(dict(n=len(rows),refused=sum(r['refused']for r in rows),joint_correct=sum(r['pred']==r['truth']for r in rows),source_upper=sum(r['source_states']==r['truth']for r in rows),routed_source_correct=sum(r['pred']==r['source_states']for r in rows)))
        stable_operand=0;stable_n=0;stable_dec_old=0;stable_dec_ret=0;factual_n=factual_old=factual_ret=missed=0;changed=0;changed_correct=0;protected_path=0;protected_n=0
        for a,b in zip(M[0],M[1],strict=True):
            for j,k in enumerate(a['keys']):
                if a['source_states'][j]==b['source_states'][j]:
                    stable_n+=1;stable_operand+=a['rows'][j]==b['rows'][j]
                    if a['truth'][j]==b['truth'][j]:
                        factual_n+=1
                        if a['pred']is not None and a['pred'][j]==a['truth'][j]:factual_old+=1;factual_ret+=b['pred']is not None and b['pred'][j]==b['truth'][j]
                    else:missed+=1
                    if a['pred']is not None and a['pred'][j]==a['truth'][j]:
                        stable_dec_old+=1;stable_dec_ret+=b['pred']is not None and b['pred'][j]==b['truth'][j]
                else:
                    changed+=1;changed_correct+=b['pred']is not None and b['pred'][j]==b['truth'][j]
            if a['source_states']==b['source_states']:
                protected_n+=1;protected_path+=a['rows']==b['rows']and a['carrier_sha']==b['carrier_sha']and a['pred']==b['pred']
        require(stable_operand==stable_n,'unchanged source-state physical donor exact')
        restore=sum(a['rows']==b['rows']and a['carrier_sha']==b['carrier_sha']and a['pred']==b['pred']for a,b in zip(M[0],M[2],strict=True));require(restore==len(inv),'exact M2 source/physical path restoration')
        out['arms'][mode]=dict(summaries=sums,changed_operands=changed,changed_correct=changed_correct,stable_operand_exact=stable_operand,stable_before_correct=stable_dec_old,stable_retained=stable_dec_ret,factual_stable_n=factual_n,factual_old_correct=factual_old,factual_retained=factual_ret,source_missed_change=missed,protected_path_exact=protected_path,protected_path_n=protected_n,restored_path_exact=restore)
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--receipts',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    d=json.loads(a.receipts.read_text());a.out.write_text(json.dumps([audit(d,s)for s in(11991,11993,11997,12001)],indent=2,allow_nan=False))
