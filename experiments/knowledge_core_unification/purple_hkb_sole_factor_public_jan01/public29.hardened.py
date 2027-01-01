"""Detached typed factor proposal alongside actual existing HKB public interface."""
from dataclasses import dataclass,asdict,field
import json
from hashlib import sha256
import numpy as np
from experiments.knowledge_core_unification.hkb.contract import encode,require
from experiments.knowledge_core_unification.hkb.lattice import Field
from experiments.knowledge_core_unification.hkb.superposition import _probe
from experiments.knowledge_core_unification.purple_hkb_public_interface_jan01.interface import ReadFrame,ProposalFrame,BodyInterface
from search27 import Prep,theta_marker,dense,stripe,canon,adjudicate,same
from fixture27 import FACTORS
from carrier29 import authority

def freeze_field(x):
 require(type(x)is Field and len(x.rows)<=8,'typed bounded factor cue field')
 return Field(tuple((i,l,tuple(w)) for i,l,w in x.rows))
@dataclass(frozen=True)
class FactorCue:
 width:int
 bound:tuple
 markers:tuple
 content:Field
 version:str='hkb.factor-cue.v1'
 def __post_init__(self):
  require(self.version=='hkb.factor-cue.v1' and type(self.width)is int and self.width in (256,512) and type(self.bound)is tuple and len(self.bound)==self.width and all(type(v) in (int,float) and np.isfinite(v) and -1<=v<=1 for v in self.bound),'bounded factor cue')
  require(type(self.markers)is tuple and len(self.markers)==len(FACTORS),'typed factor markers')
  object.__setattr__(self,'bound',tuple(map(float,self.bound)));object.__setattr__(self,'markers',tuple(freeze_field(x) for x in self.markers));object.__setattr__(self,'content',freeze_field(self.content))
 def wire(self):return encode(dict(version=self.version,width=self.width,bound=self.bound,markers=tuple(x.rows for x in self.markers),content=self.content.rows))
 def internal(self):return dict(kind='public-factor-cue',y=np.asarray(self.bound,dtype=float),markers=self.markers,content=self.content)
 @classmethod
 def from_panel(cls,q,width):return cls(width,tuple(float(v) for v in q['y']),tuple(q['markers']),q['content'])

def prepare(a,q):
 a.current();require(type(q)is FactorCue and q.width==a.access_width,'foreign factor access width');z=q.internal();ix=np.flatnonzero(z['y']);y=z['y'][ix];den=np.sum(abs(y));y=y/den if den else y;marker=theta_marker(a,z);side_pair=-.2*(marker[0][0][:,None]+marker[1][0][None,:]).ravel();side_o=-.2*marker[2][0]
 return Prep(a,ix,y,marker,side_pair,side_o,float(len(ix)/a.access_width))
class Flat:
 def __init__(self,a):
  a.current();self.state=a.state;self.full=(a.A[:,None,:]*a.O[None,:,:]).reshape(-1,a.access_width);self.full=np.frombuffer(self.full.tobytes(),'<f8').reshape(self.full.shape)
 def query(self,p):
  p.a.current();require(self.state==p.a.state,'stale full product comparison');return canon(np.arange(len(self.full)),self.full[:,p.ix]@p.y+p.full_side())
@dataclass(frozen=True)
class FactorFrame:
 owner:str
 epoch:int
 generation:str|None
 source_directory:str|None
 carrier_authority:str
 carrier_policy_sha:str
 theta_sha:str
 manifest_sha:str|None
 request_sha:str
 status:str
 winning_product:tuple|None
 candidate:tuple|None
 exact_top_two:dict|None
 factor_resonances:tuple
 source_read:dict|None
 total_products:int
 observed_routes:int
 qualified_routes:int
 version:str='hkb.factor-proposal.v1'
 source_authority:bool=field(default=False,init=False)
 execution_permitted:bool=field(default=False,init=False)
 def wire(self):return encode(asdict(self))

class FactorPublic:
 """Read-only proposal lane; not a new factual or numerical authority."""
 def __init__(self,a):
  self.a=a;self.body=a.body;self._issued=(a,self.body);self.carrier=a.authority;self.policy_sha=a.policy_sha;self.retired=False
 def _current_authority(self):
  require(self.a is self._issued[0] and self.body is self._issued[1] and authority(self.body)==(self.carrier,self.policy_sha),'changed factor public authority')
  self.body._source_ready();return self.body._state()
 def sync_after_external(self):
  st=self._current_authority()
  if self.retired:return dict(status='rebuild_required',state=st,source_replayed=False)
  if st[1] is None:return dict(status='pending_memory',state=st,source_replayed=False)
  try:
   if st==self.a.state:
    self.a.current();return dict(status='already_current',state=st,source_replayed=False)
   return self.a.follow()|dict(status='current',source_replayed=False)
  except (ValueError,TypeError,AttributeError,KeyError,IndexError):
   self.retired=True;return dict(status='rebuild_required',state=st,source_replayed=False)
 def rebuild_factor_view(self):
  st=self._current_authority();require(st[1] is not None,'source memory pending')
  from carrier29 import CarrierAdapter
  rebuilt=FactorPublic(CarrierAdapter(self.a.w,self.a.theta));require(rebuilt.body is self.body and rebuilt.a.state==st,'foreign rebuilt factor view');self.retired=True;return rebuilt
 def read(self,packet):
  self._current_authority();return self.body.read(packet)
 def verify_read(self,prior,packet):
  self._current_authority();return self.body.verify_read(prior,packet)
 def propose(self,routes,**kwargs):
  self._current_authority();return self.body.propose(routes,**kwargs) if type(self.body)is BodyInterface else self.body.gate.propose(routes,**kwargs)
 def verify_proposal(self,prior,routes,**kwargs):
  self._current_authority();return self.body.verify_proposal(prior,routes,**kwargs) if type(self.body)is BodyInterface else self.body.gate.verify_proposal(prior,routes,**kwargs)
 def propose_factor(self,cue):
  require(type(cue)is FactorCue and cue.width==self.a.access_width,'typed factor query required')
  st=self._current_authority();owner=self.body._namespace();request=sha256(cue.wire()).hexdigest()
  if st[1] is None:return FactorFrame(owner,*st,self.carrier,self.policy_sha,self.a.theta_sha,None,request,'pending_memory',None,None,None,(),None,0,0,0)
  if self.retired:return FactorFrame(owner,*st,self.carrier,self.policy_sha,self.a.theta_sha,None,request,'rebuild_required',None,None,None,(),None,0,0,0)
  if st!=self.a.state:return FactorFrame(owner,*st,self.carrier,self.policy_sha,self.a.theta_sha,None,request,'stale_factor_index',None,None,None,(),None,0,0,0)
  self.a.current();p=prepare(self.a,cue);rank=dense(p);out=adjudicate(p,cue.internal(),rank);res=();read=None
  if out['winning_product'] is not None:
   i=rank['top'];idx=np.unravel_index(i,self.a.shape)
   res=tuple(dict(factor=f,identity=self.a.axes[k][int(j)],distance=float(p.marker[k][0][j]),coverage=float(p.marker[k][1][j]),interpretation='hypothesis',source_authority=False) for k,(f,j) in enumerate(zip(FACTORS,idx)))
  if out['status']=='candidate_only':
   r=self.a.routes[out['candidate']];expected=out['proof'];packet=_probe(r.key).wire();f=self.body.read(packet)
   require(type(f)is ReadFrame and f.factual['pins']==expected['pins'] and f.geometry['proof']==expected['slot_proof'] and f.geometry['status']=='recovered' and not f.proposal_authority and not f.execution_permitted and self.body.verify_read(f,packet),'actual current public source read mismatch')
   read=json.loads(f.wire())
  require(self._current_authority()==st,'source changed during factor public read')
  return FactorFrame(owner,*st,self.carrier,self.policy_sha,self.a.theta_sha,self.a.manifest_sha,request,out['status'],out['winning_product'],out['candidate'],rank,res,read,p.total(),len(self.a.routes),len(self.a.active))
 def verify_factor(self,prior,cue):
  if type(prior)is not FactorFrame or type(cue)is not FactorCue:return False
  try:return prior.wire()==self.propose_factor(cue).wire()
  except (ValueError,TypeError,AttributeError,KeyError,IndexError):return False
