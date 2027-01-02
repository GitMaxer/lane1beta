"""Final current projected/joint replay on frozen benchmark inputs."""
import argparse,json
from pathlib import Path
from itertools import product
from .benchmark_proofs_hkb import load_core,OWNER
from .benchmark_recursive_reasoning import FULL,S,fixture
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin
from .regular_hypothetical import Proposal
from .hypothetical_conflicts import minimal_hypothetical_conflicts,verify_hypothetical_conflicts
from .hypothetical_conflict_prune import joint_hypothetical_conflicts_and_completion,verify_joint_hypothetical_diagnostic
from .benchmark_hypothetical_conflicts import small,large
from .benchmark_hypothetical_conflict_prune import make as joint_make
from .benchmark_hypothetical_conflict_prune_transfer import make as typed_make

def run(c,prior,joint,transfer):
    b=bind_hkb_read(c.read);errors=[];cases=[]
    for i in range(48):
        count=(6,8,10)[i%3];w,q,laws,t,ps=small(c,3710089+i*313,count);cases.append(('typed-small',i,w,q,laws,t,ps))
    for group,n in product(('dense_touched','disjoint_touched','path_conflict','none'),(12,16,24,32,40,48)):
        w,q,laws,t,ps,_=large(c,group,n);cases.append((group,n,w,q,laws,t,ps))
    for i in range(6):
        w,q,laws=fixture(c,6,[(0,1),(1,2)],direction='right',seed=False,guarded=True,guards=((0,'yes'),(0,'no')))
        cases.append(('preexisting',i,w,q,laws,'x5',(Proposal('unrelated','x2','edge','x3'),)))
    ref={(r['group'],r['label']):r['projected'] for r in prior['rows']};nconf=0
    for g,i,w,q,laws,t,ps in cases:
        p,fee=caller_catalog_pin(b,w,laws,owner=OWNER,context=S)
        r=minimal_hypothetical_conflicts(b,w,p,q,laws,target=t,proposals=ps,declared_universe=True,total_work_units=FULL.max_work_units-fee,budget=FULL,method='projected')
        old=ref[g,i]
        if not r.complete or (r.work+fee,len(r.incompatible),r.subset_checks)!=(old['work'],old['conflicts'],old['checks']):errors.append((g,i,'conflict_parity'))
        v=verify_hypothetical_conflicts(b,w,p,q,laws,r,target=t,proposals=ps,declared_universe=True,total_work_units=FULL.max_work_units,budget=FULL,method='projected')
        if not v.ok:errors.append((g,i,'conflict_replay',v.reason))
        nconf+=int(v.ok)
    jc=[]
    for i,(reg,n) in enumerate(product(('dense','mixed','reachable','no_conflict'),(12,16,24,32,40,48))):
        w,q,laws,t,ps,*_=joint_make(c,n,reg,4500091+i*313);jc.append(('joint',reg,n,w,q,laws,t,ps))
    for i,(reg,n) in enumerate(product(('typed_cycle','typed_reachable','typed_none'),(14,18,22,28,36,44))):
        w,q,laws,t,ps,*_=typed_make(c,n,reg,4790031+i*449);jc.append(('typed',reg,n,w,q,laws,t,ps))
    jr={(series,r['regime'],r['proposals']):r['pruned'] for series,d in (('joint',joint),('typed',transfer)) for r in d['rows']};nj=0
    for series,g,n,w,q,laws,t,ps in jc:
        p,fee=caller_catalog_pin(b,w,laws,owner=OWNER,context=S)
        r=joint_hypothetical_conflicts_and_completion(b,w,p,q,laws,target=t,proposals=ps,declared_universe=True,total_work_units=FULL.max_work_units-fee,budget=FULL)
        old=jr[series,g,n]
        if not r.complete or (r.work+fee,len(r.plans),r.pruned_masks)!=(old['work'],old['plans'],old['pruned_masks']):errors.append((series,g,n,'joint_parity'))
        v=verify_joint_hypothetical_diagnostic(b,w,p,q,laws,r,target=t,proposals=ps,declared_universe=True,total_work_units=FULL.max_work_units,budget=FULL,method='pruned')
        if not v.ok:errors.append((series,g,n,'joint_replay',v.reason))
        nj+=int(v.ok)
    # Independent varied actual preexisting controls (original six repeated
    # identical content fixtures counted as repeated, not new topologies).
    preexisting=[]
    for i in range(1,7):
        n=i+5;target=f'x{n-1}';edges=[(j,j+1) for j in range(i)]
        guards=[(j,'yes') for j in range(i)]+[(i,'yes'),(i,'no')]
        w,q,laws=fixture(c,n,edges,direction='right',seed=False,guarded=True,guards=guards,
                          extra=(('x0','reach',target,'actual-target'),) if i%2 else ())
        p,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=S);ps=(Proposal(f'unrelated{i}',f'x{n-2}','edge',f'x{n-3}'),)
        r=minimal_hypothetical_conflicts(b,w,p,q,laws,target=target,proposals=ps,declared_universe=True,total_work_units=FULL.max_work_units,budget=FULL,method='projected')
        if not r.complete or r.status!='preexisting_current_conflict' or len(r.incompatible)!=1 or r.incompatible[0].proposal_ids:errors.append((i,'varied_preexisting'))
        else:
            v=verify_hypothetical_conflicts(b,w,p,q,laws,r,target=target,proposals=ps,declared_universe=True,total_work_units=FULL.max_work_units,budget=FULL,method='branch')
            if not v.ok:errors.append((i,'preexisting_replay',v.reason))
            preexisting.append(dict(n=n,path_steps=len(r.incompatible[0].witness.path),current_goal=r.current_goal_status,verified=v.ok))
    return dict(projected_cases=len(cases),projected_final_verified=nconf,joint_cases=len(jc),joint_final_verified=nj,varied_preexisting=preexisting,errors=errors)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--prior',required=True);p.add_argument('--joint',required=True);p.add_argument('--transfer',required=True);p.add_argument('--out',required=True);a=p.parse_args();d=run(load_core(a.hkb_core),*[json.loads(Path(x).read_text()) for x in (a.prior,a.joint,a.transfer)]);Path(a.out).write_text(json.dumps(d,indent=2));print(json.dumps(d,indent=2));assert not d['errors']
