import argparse,json
from pathlib import Path
from collections import Counter
import numpy as np
from .fixture import source_fixture,Source
from .wave22_ledger import compile_ledger
from .wave22_cached_read import read
from .wave22_experience_growth import advance
from .context_reference_lease import ALL
from ..hkb.bound_world import HOME,ROLES,paired,read_packet
from ..hkb.body import KnowledgeBody
from ..global_merge.experience_core import ExperienceCore
from ..blue_wave18_context_charts.charts import fit,infer
from .wave22_factor_local import posterior as local_posterior
from ..blue_wave17_hypergraph.hypergraph import observations
from ..blue_wave17_hypergraph.benchmark import FACETS
from ..blue_wave18_ca3_source_gate.gate import require

def fixture(seed):
    M,C,U,H=source_fixture(seed+17000)
    # Preallocate identity anchors without adding observations. Rebuild the
    # pristine canonical journal from actual validated source packets, no
    # inferred label writes, exactly the original observed raw events.
    _,b=M.views();d=json.loads(b.dumps());ids=d['identities']+[f'fresh-{seed}-{i}'for i in range(24)]
    body=KnowledgeBody(d['namespace'],ids,{'sense':ROLES},deep_limit=4096)
    from ..hkb.contract import encode
    for op,r in d['actions']:
        require(op=='write'and r['revision']==0,'pristine fixture source');body.write(encode(r))
    N=ExperienceCore(body,'context-native-world',scope=HOME[0]);models,_=fit(N,C,FACETS);m=models['local_shared_theta'];triples=[tuple(FACETS[i]for i in a)for a,s in m.topology if len(a)==3];require(bool(triples),'actual FIT triple')
    return Source(N,m,triples[0],m.locations),C

def posterior(s,k):
    x,y,c=k;st,p=infer(s.owner,s.model,{s.axes[0]:x,s.axes[1]:y},s.axes[2],s.locations[c],diagnostic=True);require(st=='inferred_candidate_only','actual current posterior');q0=local_posterior(s.owner,s.model,s.axes,(x,y),c,diagnostic=True)
    require(np.max(abs(q0-p))<1e-12,'raw conditional equals legacy global mathematically')
    return q0

def audit(seed,kind):
    old,C=fixture(seed);ctx=seed%3;F=observations(old.owner,C[ctx][0],FACETS,'fit');first=F[0];key=tuple(first.labels[FACETS.index(v)]for v in old.axes[:2])+(ctx,)
    oldp={k:posterior(old,k)for k in ALL};z=first.labels[FACETS.index(old.axes[2])];target=z if kind=='consistent'else (z+1)%3
    new_owner=ExperienceCore.restore(old.owner.snapshot());packets=[];queries=[]
    # These are fresh source groups with new entity IDs, not revisions of
    # previous source IDs; independent extra events at same typed cell.
    place=(HOME[0],old.locations[ctx][1],HOME[2])
    for i in range(12):
        who=f'fresh-{seed}-{i}';lab=dict(zip(FACETS,first.labels,strict=True));lab[old.axes[2]]=target
        state={v:tuple(float(j==int(k))for j in range(3))for v,k in lab.items()}
        for s in ('a','b'):packets.append(paired('fresh-event-'+who,who+'-'+s,'fit',who,'sense','sensor',{},state,place=place))
        queries.append(read_packet(who,place=place))
    changes=new_owner.revise(tuple(packets),expected_digest=new_owner.digest());receipts=tuple(x.receipt for x in changes)
    D=tuple((f+tuple(queries),t,g)if i==ctx else (f,t,g)for i,(f,t,g)in enumerate(C))
    L=compile_ledger(old,C,reader=read);new,NL,r1=advance(old,new_owner,C,D,L)
    p1={k:posterior(new,k)for k in ALL}
    restored=ExperienceCore.restore(new_owner.snapshot());restored.revise((),receipts,expected_digest=restored.digest())
    back,_,r2=advance(new,restored,D,C,NL);p2={k:posterior(back,k)for k in ALL}
    # Strong typed flat direct conditional from independently observed actual FIT.
    fitrows=observations(new_owner,D[ctx][0],FACETS,'fit');counts=Counter((tuple(r.labels[FACETS.index(v)]for v in old.axes[:2])+(ctx,),r.labels[FACETS.index(old.axes[2])])for r in fitrows)
    flat=np.array([counts[key,j]+1/27 for j in range(3)],float);flat/=flat.sum()
    # Only the augmented group may change; a caller dropping it from roster
    # without revoking in the journal must refuse. Stale ledger also refuses.
    refusals=[]
    # Actual exact replay is idempotent, not new independent evidence.
    replay=ExperienceCore.restore(new_owner.snapshot());replay.revise(tuple(packets),expected_digest=replay.digest())
    require(replay.digest()==new_owner.digest(),'duplicate source replay not idempotent')
    # A distinct owner with an additional fresh event still retains the
    # previous 12 sources; hiding their query roster is not a revocation.
    omit=ExperienceCore.restore(new_owner.snapshot());who=f'fresh-{seed}-12'
    ex=tuple(paired('fresh-event-'+who,who+'-'+s,'fit',who,'sense','sensor',{},state,place=place)for s in ('a','b'))
    omit.revise(ex,expected_digest=omit.digest())
    unknown=tuple((f+(read_packet(f'fresh-{seed}-23',place=(HOME[0],'unobserved-context',HOME[2])),),t,g)if i==ctx else (f,t,g)for i,(f,t,g)in enumerate(C))
    for fn in (lambda:advance(new,replay,D,C,NL),lambda:advance(old,new_owner,C,D,NL),lambda:advance(old,new_owner,C,C,L),lambda:advance(new,omit,D,C,NL),lambda:advance(old,new_owner,C,unknown,L)):
        try:fn();refusals.append(False)
        except ValueError:refusals.append(True)
    require(all(refusals)and all(np.array_equal(oldp[k],p2[k])for k in ALL),'exact revoke restoration and refusal')
    return dict(seed=seed,kind=kind,key=key,old_owner=old.owner.digest(),new_owner=new_owner.digest(),restored_owner=restored.digest(),source_new_packets=len(packets),new_independent_entities=len(queries),old_source_pin=old.model.source_pin,new_source_pin=new.model.source_pin,restored_source_pin=back.model.source_pin,counts_exact=r1['exact_direct_counts']and r2['exact_direct_counts'],old_posterior=oldp[key].tolist(),new_posterior=p1[key].tolist(),typed_flat=flat.tolist(),typed_flat_exact=bool(np.allclose(p1[key],flat,rtol=0,atol=1e-14)),protected_exact=sum(np.array_equal(oldp[k],p1[k])for k in ALL if k!=key),restored_exact=sum(np.array_equal(oldp[k],p2[k])for k in ALL),guard1=r1,guard2=r2,refusals=refusals,duplicate_replay_idempotent=True,native_ticks_added=0)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();rows=[]
    for seed in (11701,11707,11711):
        for kind in ('consistent','conflict'):
            try:r=audit(seed,kind)
            except Exception as e:r=dict(seed=seed,kind=kind,error=type(e).__name__+': '+str(e))
            rows.append(r);a.out.write_text(json.dumps(rows,indent=2,allow_nan=False));print(seed,kind,r.get('restored_exact',r.get('error')),flush=True)
