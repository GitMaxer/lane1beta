"""Versioned proposal-only experimental read boundary over source-checked banks."""
from dataclasses import dataclass,field,asdict
import numpy as np
from hashlib import sha256
from experiments.knowledge_core_unification.hkb.contract import encode,require
from experiments.knowledge_core_unification.hkb.lattice import Field
from uncertainty import BatchBank
from mixture import features,flat

@dataclass(frozen=True)
class MixtureRead:
 generation:str
 epoch:int
 query_sha:str
 status:str
 proposal:tuple|None
 scores:object
 witness:tuple
 context_rivals:tuple
 execution_permitted:bool=field(default=False,init=False)
 source_authority:bool=field(default=False,init=False)
 version:str=field(default='hkb.mixture_read.v1',init=False)
 def wire(self):return encode(asdict(self))

def read(bank,rival,cue,policy):
 require(type(bank)is BatchBank and type(rival)is BatchBank and type(cue)is Field,'typed banks and cue')
 m=bank.seal.memory
 require(bank.owner is rival.owner and rival.seal.memory is m and bank.roles==rival.roles and bank.location!=rival.location,'same source generation and distinct context')
 require(bank.location[0]==rival.location[0] and bank.location[2]==rival.location[2],'context rival same scope/time')
 query=sha256(encode([m.generation,bank.location,rival.location,bank.roles,cue.rows])).hexdigest()
 def out(status,proposal=None,scores=None,witness=(),rivals=()):return MixtureRead(m.generation,m.epoch,query,status,proposal,scores,witness,rivals)
 def live():return bank._live() or rival._live() or (bank.status if bank.status!='ready' else rival.status if rival.status!='ready' else None)
 unavailable=live()
 if unavailable:return out(unavailable)
 # Support is provenance from own complete direct Atlas view, not a feature
 # manufactured by pair fit. A wrong candidate never becomes a source fact.
 fields,support=flat(bank.owner,bank.location,bank.roles[1]);rfields,_=flat(bank.owner,rival.location,rival.roles[1])
 def parity(direct,storage):
  if set(direct)!=set(storage):return False
  for key,f in direct.items():
   g=storage[key]
   if tuple((i,l) for i,l,_ in f.rows)!=tuple((i,l) for i,l,_ in g.rows):return False
   if not np.allclose([w for i,l,w in f.rows],[w for i,l,w in g.rows],rtol=0,atol=1e-8):return False
  return True
 if not parity(fields,bank.storage) or not parity(rfields,rival.storage):return out('interference')
 f=features(cue,bank.storage,rival.storage,support)
 unavailable=live()
 if unavailable:return out(unavailable)
 if f['status']!='scored':return out(f['status'])
 allowed=bool(policy.get('enabled',True) and f['margin']>1e-8)
 for k,v in policy.items():
  if k=='enabled':continue
  require(k in ('score','margin','coverage','abs','rel','joint','ctx_gap') and type(v) in (float,int) and 0<=v<=1,'finite bounded policy')
  allowed=allowed and (f[k]>=v if k in ('margin','coverage','ctx_gap') else f[k]<=v)
 k=f['best'];witness=((k,*bank.proofs[k]),)
 for label in ('abs_pair','rel_pair','joint_pair'):
  if f[label]:
   for key in f[label][:2]:
    row=(key,*bank.proofs[key]);witness=witness+(row,) if row not in witness else witness
 rival_evidence=tuple((key,*rival.proofs[key]) for key in sorted(rival.proofs))
 return out('proposal_only' if allowed else 'uncertain',k if allowed else None,f,witness,rival_evidence)
