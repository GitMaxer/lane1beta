"""Current explicit source-tag qualification for a research retention planner."""
from dataclasses import dataclass,field
import re,threading,hashlib
from hmce_identity_factor import ib,tg,pins,require
# The source grammar is deliberately tiny, entire envelope, no semantic parser.
FRAME=re.compile(rb'entity\[([A-Za-z0-9_-]{1,48})\] name\[([^\[\]\r\n]{1,128})\] (giver|receiver|observed)')
@dataclass(frozen=True,eq=False,slots=True)
class ObservationReceipt:
 adapter:object=field(repr=False)
 observation:object=field(repr=False)
 pin:object=field(repr=False)
 raw_sha:str
 group:str
@dataclass(frozen=True,eq=False,slots=True)
class RetentionReceipt:
 observation:ObservationReceipt
 anchor_digest:str
 supporting_groups:tuple
 group_id:int
 execution_permitted:bool=field(default=False,init=False)
class CurrentHMCEGroups:
 def __init__(self,namespace,qualified_groups):
  pins();require(type(namespace)is str and namespace and type(qualified_groups)is tuple and 2<=len(qualified_groups)<=64 and len(set(qualified_groups))==len(qualified_groups)and all(type(x)is str and x for x in qualified_groups),'explicit external group roster');self.binding=ib.IdentityBinding(namespace=namespace,min_groups=2);self.roster=frozenset(qualified_groups);self.seal=object();self.thread=threading.get_ident();self.closed=False
 def _check(self):require(not self.closed and self.thread==threading.get_ident(),'expired/foreign source scope')
 def observe(self,source,revision,group,raw,prior=None):
  self._check();require(type(group)is str and type(raw)is bytes and 0<len(raw)<=8192,'observed source envelope');m=FRAME.fullmatch(raw)
  if m is None or group not in self.roster:return None
  p=self.binding.register(source,revision,group,raw,prior);a,b=m.span(2);c,d=m.span(3);obs=tg.Observation(source,revision,raw,tg.Span(a,b),role=tg.Span(c,d));obs.validate();return ObservationReceipt(self.seal,obs,p,hashlib.sha256(raw).hexdigest(),group)
 def qualify(self,obs):
  self._check()
  if type(obs)is not ObservationReceipt or obs.adapter is not self.seal or obs.group not in self.roster:return None
  try:r=self.binding.explicit(obs.observation,obs.pin)
  except (ValueError,RuntimeError,LookupError):return None
  groups=tuple(sorted(set(r.independent_groups)&self.roster))
  if len(groups)<2 or r.status!='source_claim' or type(r.authorized_digest)is not str:return None
  require(hashlib.sha256(obs.observation.raw).hexdigest()==obs.raw_sha and r.pin_sha==obs.pin.claim_sha,'actual source commitment');return RetentionReceipt(obs,r.authorized_digest,groups,int(r.authorized_digest,16))
 def current(self,r):
  try:
   if type(r)is not RetentionReceipt or r.execution_permitted:return False
   x=self.qualify(r.observation);return x is not None and (x.anchor_digest,x.supporting_groups,x.group_id)==(r.anchor_digest,r.supporting_groups,r.group_id)
  except (ValueError,RuntimeError,LookupError):return False
 def revoke(self,obs):
  self._check();require(type(obs)is ObservationReceipt and obs.adapter is self.seal,'foreign observation');self.binding.revoke(obs.observation.source_id,obs.pin)
 def close(self):
  if not self.closed:self.binding.atlas.close(self.binding.owner);self.closed=True
