"""R36 controlled explicit synthetic coupling; no actual WISDM law."""
from __future__ import annotations
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
from ..goa_orange.cross_space import _SIMPLEX
from ..goa_orange_geometry.progressive_model_precision import encode
from ..goa_orange_integration.directed_score_bounds import PreparedDirectedScore
from ..goa_orange_integration.fast_directed_score_bounds import fast_bounds
from .joint_source_model import D,FACES,center_model,coordinate_box,combined_bounds
from .explicit_coupled_source import CoupledGroup,ExplicitSyntheticCoupledSource
from .coupled_missing_witness import prove_coupled,direct_coupled_oracle,validate_coupled_pairs
from .missing_ambiguity_witness import direct_robust_oracle,prove_irreducible,validate_constructive_pairs
from .current_exclusion_witness import make_current_exclusions
POLICY_SHA='2978b2546196fa94366f3b4eeab494d633aeae67650cdd270b5dd98ca1f8947d'
LOCK_SHA='c96b472f482238a267b0b67537f8e49c7469735e30a57b8c187cd93dcee27ffb'
SV='controlled_source';TV='controlled_target'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def scenario(seed,n,name):
    rng=np.random.default_rng(seed+n*31+sum(map(ord,name)));p=rng.dirichlet(np.ones(3),size=(n,FACES));x=np.zeros(D);x[0]=1.;mean=np.zeros(D);scale=np.ones(D);t=np.zeros(D*D+D)
    groups=(CoupledGroup((0,1),((0,1,2),(0,1,2))),);known=np.ones((n,FACES),bool);known[:,:2]=False
    if name=='cancel_identity':t[0]=5.;t[2]=-5.;t[4]=1.;p[0,2]=[1.,0.,0.];p[1:,2]=[0.,1.,0.]
    elif name=='cancel_permutation':
        groups=(CoupledGroup((0,1),((0,1,2),(1,0,2))),);t[0]=t[2]=5.;t[4]=1.;p[0,2]=[1.,0.,0.];p[1:,2]=[0.,1.,0.]
    elif name=='reinforce':t[0]=t[2]=1.
    elif name=='convex_interior':t[-D:-D+4]=1.
    elif name=='cancel_tie':t[0]=5.;t[2]=-5.
    elif name=='random_permutation':
        groups=(CoupledGroup((0,1),((0,1,2),tuple(map(int,rng.permutation(3))))),);x=rng.normal(size=D);mean=rng.normal(size=D)*.2;scale=rng.uniform(.5,2,D);t=np.r_[rng.normal(size=D*D),rng.random(D)];known[:,3]=False
    elif name=='observed_group':known[:,:2]=True;known[:,2]=False;t[4]=2.
    elif name=='two_groups_cancel':
        groups=(CoupledGroup((0,1),((0,1,2),(0,1,2))),CoupledGroup((2,3),((0,1,2),(1,0,2))))
        known[:,:4]=False;t[0]=5.;t[2]=-5.;t[4]=t[6]=4.;t[8]=1.;p[0,4]=[1.,0.,0.];p[1:,4]=[0.,1.,0.]
    else:raise ValueError(name)
    for g in groups:
        q=p[:,g.facets[0]].copy()
        for f,perm in zip(g.facets,g.permutations,strict=True):p[:,f]=q[:,list(perm)]
    return p,known,groups,x,t,mean,scale

def product_world_legal(r,known_points,known,groups):
    if not r.certified:return None
    b=known_points.copy();w=known_points.copy()
    for i,j in zip(*np.where(~known)):
        b[i,j]=r.best_points[j]if r.best_points else np.eye(3)[r.best_vertices[j]];w[i,j]=np.eye(3)[r.worst_vertices[j]]
    for world in (b,w):
        for g in groups:
            q=world[:,g.facets[0]]
            for f,perm in zip(g.facets,g.permutations,strict=True):
                if world[:,f].tobytes()!=q[:,list(perm)].tobytes():return False
    return True

def run(seed,n,name,depth,tier):
    p,k,g,x,t,mean,scale=scenario(seed,n,name);av=np.ones(n,bool);d=np.where(k,depth,0)
    owner_start=time.process_time_ns();owner=ExplicitSyntheticCoupledSource(f'controlled-{seed}-{n}-{name}',1,tuple(f'c{i}'for i in range(n)),g,p)
    owner_build_ms=(time.process_time_ns()-owner_start)/1e6;receipt,cells=owner.issue(k,av,d,SV,TV);audit_start=time.process_time_ns();known=owner.audit_known(receipt);audit_known_ms=(time.process_time_ns()-audit_start)/1e6
    start=time.process_time_ns();coupled_oracle=direct_coupled_oracle(known,k,av,g,x,t,mean,scale,SV,TV);coupled_oracle_ms=(time.process_time_ns()-start)/1e6
    start=time.process_time_ns();product_oracle=direct_robust_oracle(x,t,known,mean,scale,av,SV,TV);product_oracle_ms=(time.process_time_ns()-start)/1e6
    planes=encode(t,'column');theta,rad=planes.decode(np.full(D+1,tier))
    truth=center_model(t,SV,TV).score(x[None,:],((owner.audit_full()@_SIMPLEX).reshape(n,D)-mean)/scale,source_view=SV,target_view=TV)[0]
    for oracle in (coupled_oracle,product_oracle):
        assert np.all(np.asarray(oracle.lower)<=truth)and np.all(truth<=np.asarray(oracle.upper))
        if oracle.winner is not None:assert oracle.winner==int(np.argmin(truth))
    r=prove_coupled(owner,receipt,cells,x,theta,rad,planes.max_ref,mean,scale)
    if r.certified:assert coupled_oracle.winner is None
    pair_checks=0;min_gap=None
    if r.pairs:
        gaps=validate_coupled_pairs(known,k,g,r,x,t,mean,scale,SV,TV);pair_checks=len(gaps);min_gap=min(gaps)
    # Product witness at exactly same current source cells and model radius.
    start=time.process_time_ns();prep=PreparedDirectedScore(center_model(theta,SV,TV),x,mean,scale);b=fast_bounds(prep,cells);lo,hi=coordinate_box(prep,cells);bounds=combined_bounds(x,theta,rad,planes.max_ref,b.lower,b.upper,b.facet_width,lo,hi,av);codes=np.array([c.codes for c in cells]);prod=None
    if bounds.winner is None:
        ctx=make_current_exclusions(bounds,prep,x,theta,rad,planes.max_ref,(d,codes),k,av,SV,TV)
        prod=prove_irreducible(prep,x,theta,rad,planes.max_ref,cells,k,av,engine='gated_interior',current_prefix=(d,codes),current_context=(ctx,SV,TV))
    product_cpu_ms=(time.process_time_ns()-start)/1e6
    product_proof=prod is not None and prod.certified;product_pairs=0;legal=None
    if product_proof:
        assert product_oracle.winner is None
        gp=validate_constructive_pairs(known,k,x,t,mean,scale,prod.best_vertices,prod.worst_vertices,prod.pairs,SV,TV,best_points=prod.best_points);assert all(z>=l>0. for z,(_,_,l)in zip(gp,prod.pairs,strict=True));product_pairs=len(gp)
        legal=product_world_legal(prod,known,k,g)
    if name in ('cancel_identity','cancel_permutation','two_groups_cancel'):
        assert coupled_oracle.winner==0 and not r.certified and product_oracle.winner is None
    if name in ('reinforce','convex_interior','observed_group'):
        assert coupled_oracle.winner is None and r.certified
    if name=='cancel_tie':assert not r.certified and coupled_oracle.winner is None
    outside=product_proof and coupled_oracle.winner is not None
    if outside:assert legal is False
    return dict(seed=seed,n=n,scenario=name,depth=depth,tier=tier,controlled_law=tuple((a.facets,a.permutations)for a in g),coupled_direct_winner=coupled_oracle.winner,product_direct_winner=product_oracle.winner,product_current_winner=bounds.winner,
        coupled_proof=r.certified,product_proof=product_proof,product_world_jointly_legal=legal,product_out_of_scope_false_refusal=outside,coupled_status=r.status,
        coupled_pair_checks=pair_checks,product_pair_checks=product_pairs,minimum_coupled_gap=min_gap,coupled_pairs=r.pairs,coupled_best_latents=r.best_latents,coupled_worst_latents=r.worst_latents,
        direct_interval_checks=4*n,coupled_direct_cpu_ms=coupled_oracle_ms,product_direct_cpu_ms=product_oracle_ms,product_witness_cpu_ms=product_cpu_ms,coupled_witness_cpu_ms=r.proof_cpu_ms,
        law_initial_audit_bytes=owner.initial_audit_bytes,law_initial_audit_cpu_ms=owner.initial_audit_cpu_ms,owner_build_cpu_ms=owner_build_ms,oracle_known_audit_bytes=owner.initial_audit_bytes+receipt.issue_known_prefix_bytes+int(k.sum())*3*8,oracle_known_audit_cpu_ms=audit_known_ms,law_issue_full_audit_bytes=receipt.issue_full_audit_bytes,law_issue_known_prefix_bytes=receipt.issue_known_prefix_bytes,law_issue_cpu_ms=receipt.issue_cpu_ms,
        law_requal_full_audit_bytes=r.law_full_audit_bytes,law_requal_known_prefix_bytes=r.law_known_prefix_bytes,law_requal_cpu_ms=r.qualification_cpu_ms,
        source_packet_bytes=sum(map(len,receipt.packets)),model_read_bytes=planes.read_bytes(np.full(D+1,tier)),coupled_hypothetical_packet_bytes=r.hypothetical_packet_bytes,
        coupled_local_numeric_bytes=r.local_numeric_bytes,product_hypothetical_packet_bytes=prod.hypothetical_packet_bytes if prod else 0,product_local_numeric_bytes=prod.local_numeric_bytes if prod else 0,
        source_authority=False,native_execution=False)

def controls():
    p,k,g,x,t,m,s=scenario(36011,4,'cancel_identity');owner=ExplicitSyntheticCoupledSource('controlled-refusal',1,tuple(f'c{i}'for i in range(4)),g,p);av=np.ones(4,bool);rad=np.zeros(D+1);out=[]
    for name in ('mixed','unavailable','full'):
        kk=k.copy();a=av.copy()
        if name=='mixed':kk[0,0]=True
        elif name=='unavailable':a[0]=False;kk&=a[:,None]
        else:kk[:]=True
        r,c=owner.issue(kk,a,np.where(kk,3,0),SV,TV);res=prove_coupled(owner,r,c,x,t,rad,5.,m,s);assert not res.certified
        out.append(dict(name=name,status=res.status))
    r,c=owner.issue(k,av,np.where(k,3,0),SV,TV)
    try:prove_coupled(ExplicitSyntheticCoupledSource('controlled-refusal',2,owner.candidate_ids,g,p),r,c,x,t,rad,5.,m,s)
    except ValueError:out.append(dict(name='stale_owner_revision',status='refused'))
    else:raise AssertionError
    object.__setattr__(r,'scope_sha','forged')
    try:prove_coupled(owner,r,c,x,t,rad,5.,m,s)
    except ValueError:out.append(dict(name='tampered_receipt',status='refused'))
    else:raise AssertionError
    return out

def main():
    a=argparse.ArgumentParser();a.add_argument('--out',type=Path,required=True);p=a.parse_args();base=Path(__file__).parent
    f=base/'R36_CONTROLLED_BENCHMARK_LOCK.json'
    if sha(f)!=LOCK_SHA or sha(base/'R36_EXPLICIT_COUPLED_SIMPLEX_PROTOCOL.json')!=POLICY_SHA:raise ValueError('controlled protocol changed')
    lock=json.loads(f.read_text());out=dict(policy_sha=POLICY_SHA,lock_sha=LOCK_SHA,records=[],controls=controls())
    for seed in lock['seed']:
      for n in lock['candidate_counts']:
       for name in lock['scenarios']:
        for d in lock['depths']:
         for tier in lock['model_tiers']:out['records'].append(run(seed,n,name,d,tier))
       p.out.write_text(json.dumps(out,separators=(',',':'),allow_nan=False)+'\n');print('R36 controlled',seed,n,len(out['records']),flush=True)
if __name__=='__main__':main()
