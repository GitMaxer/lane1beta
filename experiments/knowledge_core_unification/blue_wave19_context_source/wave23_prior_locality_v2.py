"""Retention certificate for unchanged local evidence when a context-wide
guard fails after unrelated new observations. This is not permission to
admit changed tuples or new facts. Exact original and current authorities,
complete typed local observation witness and count slice must be identical.
"""
from dataclasses import dataclass
from hashlib import sha256
import json
from .authority import issue,issued,current
from .wave23_local_state_fast import query_batch
from .wave23_local_state import LocalStateLease
from ..blue_wave18_ca3_source_gate.gate import require

@dataclass(frozen=True)
class LocalCarry:
    prior_pin:str
    prior_owner:str
    current_pin:str
    current_owner:str
    old_lease:str
    new_lease:str
    old_journal_pin:str
    rows:tuple
    def digest(self):return sha256(json.dumps(vars(self),sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def verify_lineage(prior,current_source):
    A=json.loads(prior.owner.snapshot())['payload'];B=json.loads(current_source.owner.snapshot())['payload']
    a=A['hkb']['actions'];b=B['hkb']['actions']
    require(A['scope']==B['scope']and len(b)>len(a)and b[:len(a)]==a,'canonical append-only HKB journal lineage')
    # Independent owners with merely identical posterior arrays cannot be
    # substituted for the actual source revision history.
    return sha256(json.dumps(a,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def compile_carry(prior,old,current_source,new):
    require(type(old)is LocalStateLease and type(new)is LocalStateLease and issued(old)and issued(new),'two issued local authorities')
    require(old.owner_pin!=new.owner_pin and old.theta==new.theta and old.axes==new.axes and old.policy==new.policy and old.threshold==new.threshold and old.support_policy==new.support_policy,'actual same-policy source revision')
    lineage=verify_lineage(prior,current_source)
    P={k:(status,state)for k,status,state in query_batch(prior,old)}
    N={k:(status,state)for k,status,state in query_batch(current_source,new)}
    A={r[0]:r for r in old.rows};B={r[0]:r for r in new.rows}
    require(tuple(A)==tuple(B),'exact canonical tuple roster')
    rows=[]
    for k in A:
        status,state=N[k]
        if status=='refused' and P[k][0]!='refused' and A[k]==B[k]:
            rows.append((k,'retained_prior_local_evidence',P[k][1],A[k][-1]))
        else:
            rows.append((k,status,state,B[k][-1]))
    return issue(LocalCarry(old.source_pin,old.owner_pin,new.source_pin,new.owner_pin,old.digest(),new.digest(),lineage,tuple(rows)))

def query_carry(prior,old,current_source,new,carry):
    require(type(carry)is LocalCarry and issued(carry),'issued carry certificate')
    require((carry.prior_pin,carry.prior_owner,carry.current_pin,carry.current_owner,carry.old_lease,carry.new_lease)==(old.source_pin,old.owner_pin,new.source_pin,new.owner_pin,old.digest(),new.digest()),'exact carry lineage')
    # Revalidate both owner authorities even when a caller retained an old
    # table. Prior evidence is not an alias for the new canonical owner.
    query_batch(prior,old);query_batch(current_source,new)
    require(verify_lineage(prior,current_source)==carry.old_journal_pin,'exact unchanged prefix lineage')
    return carry.rows
