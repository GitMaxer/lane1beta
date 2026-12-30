"""Source-qualified opaque HMCE identity factor, not authority or native writer."""
from dataclasses import dataclass,field
from pathlib import Path
import hashlib,json
import numpy as np
import identity_binding as ib
import typed_geometry as tg
import vendor_hmce_typed_atlas as donor
PINS={'identity_binding.py':'2394343b7e1fbaafeae613a9d837094f36d815f00d7452a0d33ed0913223f785','typed_geometry.py':'ca2a99f66847c1429af6506b7c6c28c50e24b8e0f727b00e4cf5134997548e3c','vendor_hmce_typed_atlas.py':'19b54cf735a36c3ed265e7ee946a9e3a1d06731fa476d5765e7afd88e5687e13'}
def require(c,m):
 if not c:raise ValueError(m)
def pins():
 for m in(ib,tg,donor):
  p=Path(m.__file__);require(PINS[p.name]==hashlib.sha256(p.read_bytes()).hexdigest(),'exact HMCE Wave5 donor pin')
def atom(seed,dim,digest):
 h=hashlib.sha256(json.dumps([seed,dim,'hmce-current-opaque-anchor-v1',digest],separators=(',',':')).encode()).digest();g=np.random.default_rng(int.from_bytes(h[:16],'little'));return g.integers(0,2,dim,dtype=np.int8)*2-1
@dataclass(frozen=True,eq=False,slots=True)
class FactorReceipt:
 adapter:object=field(repr=False)
 pin:object=field(repr=False)
 observation_sha:str
 identity_digest:str
 claim_sha:str
 reference_digest:str|None
 values:bytes
 factor_sha:str
 execution_permitted:bool=field(default=False,init=False)
 def vector(self):return np.frombuffer(self.values,dtype=np.int8)
class OpaqueIdentityFactor:
 def __init__(self,binding,seed,dim):
  pins();require(type(binding)is ib.IdentityBinding and type(seed)is int and type(dim)is int and 1<=dim<=65536,'bounded exact donor binding');self.binding=binding;self.seed=seed;self.dim=dim;self.reference=None;self._seal=object();self._issued=False;self._cache={}
 def _resolve(self,obs,pin):
  r=self.binding.explicit(obs,pin);require(r.status=='source_claim'and type(r.authorized_digest)is str and len(r.authorized_digest)==64 and r.pin_sha==pin.claim_sha,'explicit current opaque identity claim');return r
 def set_reference(self,obs,pin):
  require(self.reference is None and not self._issued,'reference coordinate origin immutable before first issue');self.reference=self._resolve(obs,pin).authorized_digest;return self.reference
 def issue(self,obs,pin):
  r=self._resolve(obs,pin);key=(r.authorized_digest,self.reference);raw=self._cache.get(key)
  if raw is None:
   v=atom(self.seed,self.dim,r.authorized_digest)
   if self.reference is not None:v*=atom(self.seed,self.dim,self.reference)
   raw=v.tobytes();self._cache[key]=raw
  self._issued=True;return FactorReceipt(self._seal,pin,obs.receipt_sha(),r.authorized_digest,r.pin_sha,self.reference,raw,hashlib.sha256(raw).hexdigest())
 def current(self,receipt,obs,pin):
  try:
   require(type(receipt)is FactorReceipt and receipt.adapter is self._seal and receipt.pin is pin and receipt.execution_permitted is False,'foreign source factor receipt')
   q=self.issue(obs,pin);return (q.observation_sha,q.identity_digest,q.claim_sha,q.reference_digest,q.values,q.factor_sha)==(receipt.observation_sha,receipt.identity_digest,receipt.claim_sha,receipt.reference_digest,receipt.values,receipt.factor_sha)
  except (ValueError,RuntimeError,LookupError):return False
 def apply(self,receipt,obs,pin,vector):
  require(self.current(receipt,obs,pin),'stale/unqualified source factor');v=np.asarray(vector);require(v.shape[-1]==self.dim and v.dtype.kind=='f'and np.all(np.isfinite(v)),'actual finite feature geometry');return v*receipt.vector()
