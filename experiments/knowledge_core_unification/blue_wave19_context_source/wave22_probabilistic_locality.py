"""Preserve an already-qualified probabilistic context across an unrelated
canonical revision, ONLY with exact source cohort and posterior equality.
Changed contexts keep their fresh guard, including refusals. An inherited
certificate is not a blanket diagnostic bypass and never authorizes a token.
"""
from dataclasses import dataclass,replace
from hashlib import sha256
import json
import numpy as np
from .authority import issue,issued,current
from .wave22_probabilistic_lease import ProbabilisticLease,compile
from .wave22_cached_read import read
from .context_reference_lease import ALL,frame_arrays
from .factor_frame import NAMES,SIMPLEX
from ..blue_wave18_context_charts.charts import infer
from ..blue_wave18_ca3_source_gate.gate import require

@dataclass(frozen=True)
class LocalLease:
    base:ProbabilisticLease
    parent:str
    unchanged:tuple
    inherited:tuple
    observed_proof:tuple
    def digest(self):return sha256(json.dumps(dict(base=self.base.digest(),parent=self.parent,unchanged=self.unchanged,inherited=self.inherited,proof=self.observed_proof),sort_keys=True,separators=(',',':')).encode()).hexdigest()

def prob(source,key,diagnostic=False):
    x,y,c=key;status,p=infer(source.owner,source.model,{source.axes[0]:x,source.axes[1]:y},source.axes[2],source.locations[c],diagnostic=diagnostic)
    require(status=='inferred_candidate_only','actual current posterior');return np.asarray(p)
def query(source,lease,key):
    require(type(lease)is LocalLease and issued(lease) and current(lease.base,source,lease.base.source_pin) and source.owner.digest()==lease.base.owner_pin and source.axes==lease.base.axes and source.locations==lease.base.locations and source.model.topology==lease.base.theta,'current local probabilistic authority')
    if key not in ALL:return 'unsupported',None,None
    b=lease.base;c=key[2]
    if not b.guard[c][1]or not dict((k,ok)for k,n,ok in b.support)[key]:return 'unqualified',None,None
    p=prob(source,key,diagnostic=(c in lease.inherited))
    ps=tuple(map(int,np.flatnonzero(p>=1-b.q[c]-1e-12)))
    if not ps:return 'unqualified',None,None
    x,y,c=key;q,d,k=SIMPLEX[x],SIMPLEX[y],SIMPLEX[c];rel=p@SIMPLEX;ref=np.asarray(dict(b.references)[key[:2]]);delta=(p-ref)@SIMPLEX
    vals=dict(zip(NAMES,(q,d,k,rel,np.kron(q,d),np.kron(k,rel),delta),strict=True))
    status,z=frame_arrays(b.calibration,vals)
    if status!='encoded':return status,None,None
    return ('candidate_singleton'if len(ps)==1 else 'inferred_uncertain'),ps,z

def advance(old,new,old_lease,original,cohorts):
    require(type(old_lease)is ProbabilisticLease and current(old_lease,old,old_lease.source_pin)and old_lease.owner_pin==old.owner.digest(),'old current probabilistic certificate')
    require(old.owner.digest()!=new.owner.digest() and old_lease.original_pin==original.digest(),'actual new canonical owner, same frozen calibration')
    A,loc,pin=read(old.owner,cohorts);B,loc1,pin1=read(new.owner,cohorts)
    require(loc==loc1==old.locations==new.locations and pin==old_lease.source_pin and pin1==new.model.source_pin and old.model.topology==new.model.topology,'exact source cohort pins and fixed theta')
    fresh=compile(new,original,cohorts);q=list(fresh.q);g=list(fresh.guard);support=list(fresh.support);unchanged=[];inherited=[];proof=[]
    for c in range(3):
        if A[c]!=B[c]:continue
        unchanged.append(c)
        # Exact source sample equality is not enough if new model borrowed
        # information. Require full observed posterior equality as well.
        eq=all(np.array_equal(prob(old,k,diagnostic=True),prob(new,k,diagnostic=True))for k in ALL if k[2]==c)
        if not eq or not old_lease.guard[c][1]:continue
        q[c]=old_lease.q[c];g[c]=old_lease.guard[c];support=[v for v in support if v[0][2]!=c]+[v for v in old_lease.support if v[0][2]==c]
        inherited.append(c);proof.append((c,len(A[c][0]),len(A[c][1]),len(A[c][2]),sha256(json.dumps([[vars(r)for r in p]for p in A[c]],sort_keys=True,separators=(',',':')).encode()).hexdigest()))
    base=issue(replace(fresh,q=tuple(q),guard=tuple(g),support=tuple(sorted(support))))
    return issue(LocalLease(base,old_lease.digest(),tuple(unchanged),tuple(inherited),tuple(proof)))
