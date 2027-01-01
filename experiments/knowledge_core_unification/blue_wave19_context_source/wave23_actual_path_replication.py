"""Fresh detached role-path assay on three independent archived native
physical owners. Actual historical row hashes and source evidence checked.
No new physical ticks and no target ID in carrier. Per-owner fitted probes;
no cross-owner coordinate alignment claimed."""
import argparse,json,itertools
from pathlib import Path
import numpy as np
from .wave23_actual_path_geometry import require,sha,unit,carrier,fit,UP

def score(X,W,labels,rows,K):
    z=np.concatenate([X,np.ones((len(X),1))],axis=1)@W
    out=np.stack([z[:,:K].argmax(1),z[:,K:].argmax(1)],axis=1);correct=np.all(out==labels,axis=1)
    by={(i,j):bool(c)for(i,j,_,_),c in zip(rows,correct,strict=True)}
    return dict(first=int((out[:,0]==labels[:,0]).sum()),second=int((out[:,1]==labels[:,1]).sum()),joint=int(correct.sum()),n=len(labels),both_reversed=sum(c and by[j,i]for(i,j),c in by.items()if i<j),reversed_n=len(labels)//2)

def run(data,split_seed,certified=False):
    B=data['repair_bank'];tab={int(k):np.asarray(v,float)for k,v in B['bank'].items()};classes={}
    if certified:
        cases={r['prompt']:r for r in data['cases']if r['split']=='train'};post={r['case_id']:r for r in data['arms']['M0']['post']['rows']};rec=data['arms']['M0']['transport']
    for i,w in B['witnesses'].items():
        i=int(i)
        if i not in tab:continue
        require(sha(tab[i])==w['pole_sha'] and w['model_pin']==data['source']['source_pins'][0],'exact actual source-compatible row')
        p=np.asarray(w['posterior']);require(float(p.max())>=.95,'independently observed source confidence')
        if certified:
            ok=False
            for prompt in w['sources']:
                r=cases.get(prompt)
                if r is None:continue
                q=post[r['key']]
                actual=any(t['prompt']==prompt and t.get('selected_index')==i and t.get('selected_sha')==w['pole_sha']for t in rec)
                ok|=bool(actual and q['learned_eos'] and q['observed_output'].strip()==r['answer'])
            if not ok:continue
        classes[i]=int(p.argmax())
    tab={i:tab[i]for i in classes};K=3;group={j:sorted(i for i,s in classes.items()if s==j)for j in range(K)}
    if min(map(len,group.values()))<7:return dict(seed=data['seed'],split_seed=split_seed,certified=certified,status='insufficient_disjoint_physical_rows',group_sizes=list(map(len,group.values())))
    rng=np.random.default_rng(split_seed);F,C,H=[],[],[]
    for v in group.values():
        idx=rng.permutation(v).tolist();F+=idx[:4];C+=idx[4:6];H+=idx[6:]
    require(len(set(F+C+H))==len(tab),'no overlapping physical rows')
    R=rng.normal(size=(64,len(UP[0])))/np.sqrt(64);P=np.linalg.qr(rng.normal(size=(64,64)))[0];Q=np.linalg.qr(rng.normal(size=(64,64)))[0]
    pairs=lambda ids:[(i,j,classes[i],classes[j])for i,j in itertools.permutations(ids,2)if classes[i]!=classes[j]]
    Fp,Cp,Hp=map(pairs,(F,C,H));target=lambda rows:np.array([[a,b]for _,_,a,b in rows])
    y=target(Fp);yf=np.concatenate([np.eye(K)[y[:,0]],np.eye(K)[y[:,1]]],axis=1);cal,held=target(Cp),target(Hp)
    result=dict(seed=data['seed'],split_seed=split_seed,certified=certified,status='complete',source_pin=data['source']['source_pins'][0],physical_splits=dict(fit=F,cal=C,held=H),arms={})
    for mode in ('static','weighted','wedge','role_block','symmetric_sham'):
        x,xc,xh=(np.stack([carrier(tab[i],tab[j],mode,R,P,Q)for i,j,_,_ in rows])for rows in(Fp,Cp,Hp))
        candidates=[]
        for r in (.001,.01,.1,1.):
            W=fit(x,yf,r);s=score(xc,W,cal,Cp,K);candidates.append((s['joint'],s['first']+s['second'],-r,W))
        win=max(candidates,key=lambda v:v[:3]);s=score(xh,win[3],held,Hp,K)
        ix={(i,j):z for (i,j,_,_),z in zip(Hp,xh,strict=True)}
        reverse=[float(np.linalg.norm(z-ix[j,i]))for(i,j),z in ix.items()if i<j]
        result['arms'][mode]=dict(s,reg=-win[2],cal_joint=win[0],reversal_distinct=sum(x>1e-8 for x in reverse))
    A=np.stack([unit(tab[i])for i in F]);Y=np.eye(K)[[classes[i]for i in F]]
    CA=np.stack([unit(tab[i])for i in C]);cy=np.asarray([classes[i]for i in C])
    cand=[]
    for r in (.001,.01,.1,1.):
        W=fit(A,Y,r);p=(np.concatenate([CA,np.ones((len(C),1))],1)@W).argmax(1);cand.append((int((p==cy).sum()),-r,W))
    win=max(cand,key=lambda q:q[:2]);HA=np.stack([unit(tab[i])for i in H]);pp=(np.concatenate([HA,np.ones((len(H),1))],1)@win[2]).argmax(1);pred=dict(zip(H,map(int,pp),strict=True))
    result['factorized_control']=dict(single_n=len(H),single_correct=sum(pred[i]==classes[i]for i in H),joint=sum(pred[i]==a and pred[j]==b for i,j,a,b in Hp),n=len(Hp),reg=-win[1])
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--receipts',nargs='+',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    R=[]
    for f in a.receipts:
        d=json.loads(f.read_text());require(d['status']=='complete','completed earlier physical owner')
        for s in (11941,11943,11947,11953):
            for cert in (False,True):R.append(run(d,s,cert))
    a.out.write_text(json.dumps(R,indent=2,allow_nan=False))
