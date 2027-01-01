"""Actual same-current candidate archive replay; never grants physical authority."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from experiments.knowledge_core_unification.yellow.y614.calibrate import load,SEEDS
POLICIES=('event','route','markov')
def rank(rows,key,k):
    assert 1<=k<=len(rows)
    return sorted(rows,key=lambda r:(-key(r),r['mass'],r['zone']))[:k]
def consume(nominees):
    active_attempts=0;examined=0
    for r in nominees:
        examined+=1
        if not r['active']:continue
        active_attempts+=1
        if r['qualified']:
            return dict(qualified=True,zone=r['zone'],active_attempts=active_attempts,examined=examined,tonic=r['tonic'],mass=r['mass'])
    return dict(qualified=False,zone=None,active_attempts=active_attempts,examined=examined)
def beta_prior(rows):
    a=[r for r in rows if r['active']];n=len(a);success=sum(r['qualified'] for r in a);p=(1+success)/(2+n)
    alpha=np.full(4,4*p);beta=np.full(4,4*(1-p))
    for r in a:
        z=r['zone'];alpha[z]+=int(r['qualified']);beta[z]+=int(not r['qualified'])
    return alpha,beta
def beta_score(r,alpha,beta):
    z=r['zone'];return r['markov']*float(alpha[z]/(alpha[z]+beta[z]))
def add(o,arm):
    for k in ('qualified','active_attempts','examined'):o[k]+=int(arm[k])
    if arm['qualified']:o['success_tonic']+=arm['tonic'];o['success_mass']+=arm['mass']
def empty():return dict(qualified=0,active_attempts=0,examined=0,success_tonic=0,success_mass=0)
def main(root,caldir,route_lock,event_lock):
    owners,pins=load(root,caldir,route_lock,event_lock)
    for s in SEEDS:
        au=json.loads((root/f'{s}.audit.json').read_text())
        for p,a in zip(owners[s],au['panels'],strict=True):
            for r in p['rows']:
                row=a['arms'][str(r['zone'])]
                if r['qualified']:r['tonic']=row['tonic_units']
    out=[]
    for s in SEEDS:
        other=[r for z in SEEDS if z!=s for panel in owners[z] for r in panel['rows']]
        alpha,beta=beta_prior(other);af=alpha.copy();bf=beta.copy()
        acc={k:{'k1':empty(),'k2':empty(),'dual_success':0,'both_success_extra_mass':0,'both_success_extra_tonic':0} for k in POLICIES}
        learning={k:empty() for k in ('adaptive','frozen','markov')}
        changes=0;oracle=0;alpha_updates=0;beta_updates=0;panels=[]
        for p in owners[s]:
            rows=p['rows']
            if not rows:panels.append(dict(slot=p['slot'],admission=p['admission']));continue
            # Nominate and seal all policy lists without using current labels; consume only after.
            primary={k:rank(rows,lambda r:r['active_p'] if k=='route' else r[k],2) for k in POLICIES}
            a=rank(rows,lambda r:beta_score(r,alpha,beta),1);f=rank(rows,lambda r:beta_score(r,af,bf),1)
            changes+=int(a[0]['zone']!=f[0]['zone'])
            oracle+=int(any(r['qualified'] for r in rows))
            o=dict(slot=p['slot'],shortlists={},adaptive_zone=a[0]['zone'],frozen_zone=f[0]['zone'])
            for k,selected in primary.items():
                k1=consume(selected[:1]);k2=consume(selected)
                add(acc[k]['k1'],k1);add(acc[k]['k2'],k2)
                if k1['qualified'] and k2['qualified']:
                    acc[k]['dual_success']+=1;acc[k]['both_success_extra_mass']+=k2['mass']-k1['mass'];acc[k]['both_success_extra_tonic']+=k2['tonic']-k1['tonic']
                o['shortlists'][k]=dict(nomination=[r['zone'] for r in selected],k1=k1,k2=k2)
            for k,selected in [('adaptive',a),('frozen',f),('markov',primary['markov'][:1])]:
                o[k]=consume(selected);add(learning[k],o[k])
            selected=a[0]
            if selected['active']:
                z=selected['zone'];alpha[z]+=int(selected['qualified']);beta[z]+=int(not selected['qualified']);alpha_updates+=int(selected['qualified']);beta_updates+=int(not selected['qualified'])
            panels.append(o)
        out.append(dict(seed=s,shortlists=acc,learning=learning,adaptive_different_nominations=changes,own_success_updates=alpha_updates,own_failure_updates=beta_updates,oracle=oracle,panels=panels))
    pooled={}
    for k in POLICIES:
        a=[o['shortlists'][k] for o in out];v={h:{t:sum(k0[h][t] for k0 in a) for t in empty()} for h in ('k1','k2')}
        gains=[k0['k2']['qualified']-k0['k1']['qualified'] for k0 in a]
        v.update(gains=gains,dual_success=sum(k0['dual_success'] for k0 in a),both_success_extra_mass=sum(k0['both_success_extra_mass'] for k0 in a),both_success_extra_tonic=sum(k0['both_success_extra_tonic'] for k0 in a),strict_archive_gate=sum(g>0 for g in gains)>=2 and all(g>=0 for g in gains) and sum(gains)>=2)
        pooled[k]=v
    learning={k:{t:sum(o['learning'][k][t] for o in out) for t in empty()} for k in ('adaptive','frozen','markov')}
    g=[o['learning']['adaptive']['qualified']-o['learning']['frozen']['qualified'] for o in out]
    return dict(owners=out,pins=pins,pooled=pooled,beta_learning=learning,beta_owner_gains=g,beta_strict_archive_gate=sum(t>0 for t in g)>=2 and all(t>=0 for t in g) and learning['adaptive']['qualified']>=learning['markov']['qualified'],oracle=sum(o['oracle'] for o in out),committed=0,speculative=0,physical_authority=False,production_activation=False)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('cal',type=Path);p.add_argument('route_lock',type=Path);p.add_argument('event_lock',type=Path);p.add_argument('out',type=Path);a=p.parse_args();d=main(a.raw,a.cal,a.route_lock,a.event_lock);a.out.write_text(json.dumps(d,indent=2));print({k:v for k,v in d.items() if k not in ('owners','pins')})
