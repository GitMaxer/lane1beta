"""Matched-angle / CAL-only angle selection and independent noisy physical
row holdout. Four archived actual native owners, zero new native ticks."""
import argparse,json,itertools
from pathlib import Path
import numpy as np
from .wave23_actual_path_geometry import require,sha,fit
from .wave23_actual_path_replication import score
from .wave23_walsh_path import parameters,carrier,COST

MODES=('weighted','wedge','role_block','rank2_wedge','walsh_wedge1','walsh_wedge4','symmetric_sham')
ANGLES=(.08,.14,.22,.35,.5)

def audit(d,seed):
    B=d['repair_bank'];tab={int(k):np.asarray(v,float)for k,v in B['bank'].items()};classes={}
    for i,w in B['witnesses'].items():
        i=int(i)
        if i not in tab:continue
        require(sha(tab[i])==w['pole_sha'],'actual native row hash')
        classes[i]=int(w['state'])if 'state'in w else int(np.argmax(w['posterior']))
    K=max(classes.values())+1;rng=np.random.default_rng(seed);group={j:sorted(i for i,s in classes.items()if s==j)for j in range(K)}
    require(min(map(len,group.values()))>=5,'disjoint source-state physical rows')
    F,C,H=[],[],[]
    for v in group.values():
        idx=rng.permutation(v).tolist();n=3 if min(map(len,group.values()))<7 else 4;m=1 if n==3 else 2
        F+=idx[:n];C+=idx[n:n+m];H+=idx[n+m:]
    require(len(set(F+C+H))==len(tab),'no overlapping physical addresses')
    pairs=lambda ids:[(i,j,classes[i],classes[j])for i,j in itertools.permutations(ids,2)if classes[i]!=classes[j]]
    Fp,Cp,Hp=map(pairs,(F,C,H));target=lambda r:np.array([[a,b]for _,_,a,b in r]);y=target(Fp);yf=np.concatenate([np.eye(K)[y[:,0]],np.eye(K)[y[:,1]]],axis=1);cal,held=target(Cp),target(Hp)
    params=parameters(seed+501)
    # Isotropic noise per independent physical row, reused by all arms.
    # .10 and .25 are vector L2 scales, not simulated hardware.
    def noisy(ids,sigma):return {i:tab[i]+rng.normal(size=64)*sigma/8 for i in ids}
    Cn=noisy(C,.10);Hn=[noisy(H,.10),noisy(H,.25)]
    result=dict(owner=d['seed'],seed=seed,physical_splits=dict(fit=F,cal=C,held=H),arms={})
    for mode in MODES:
        angles=[]
        for angle in ANGLES:
            enc=lambda rows,t:np.stack([carrier(t[i],t[j],mode,params,angle)for i,j,_,_ in rows])
            x,xc,xcn=enc(Fp,tab),enc(Cp,tab),enc(Cp,Cn)
            cand=[]
            for reg in(.001,.01,.1,1.):
                W=fit(x,yf,reg);a=score(xc,W,cal,Cp,K);b=score(xcn,W,cal,Cp,K)
                cand.append((a['joint']+b['joint'],min(a['joint'],b['joint']),-reg,W))
            win=max(cand,key=lambda q:q[:3]);held_scores=[score(enc(Hp,q),win[3],held,Hp,K)for q in (tab,*Hn)]
            angles.append(dict(angle=angle,sine_energy=float(np.sin(angle)**2),reg=-win[2],cal_total=win[0],cal_worst=win[1],cal_n=2*len(Cp),held=held_scores))
        # Fixed CAL-only rule: smallest angle attaining >=90% total CAL and
        # >=80% of each clean/noisy panel, else best CAL with smaller angle.
        good=[a for a in angles if a['cal_total']>=.90*a['cal_n']and a['cal_worst']>=.8*len(Cp)]
        selected=min(good,key=lambda q:q['angle'])if good else max(angles,key=lambda q:(q['cal_total'],q['cal_worst'],-q['angle']))
        result['arms'][mode]=dict(cost=COST[mode],angles=angles,selected=selected['angle'],adaptive=selected['held'])
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--receipts',nargs='+',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    result=[]
    for f in a.receipts:
        d=json.loads(f.read_text());require(d['status']=='complete','completed actual historical native owner')
        for seed in(11961,11969,11971):result.append(audit(d,seed))
    a.out.write_text(json.dumps(result,indent=2,allow_nan=False))
