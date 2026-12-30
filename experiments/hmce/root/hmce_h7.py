"""HMCE H7: exact live typed-atlas receipt -> bounded packed observation record."""
from __future__ import annotations
import dataclasses,hashlib,json,math
import numpy as np
from typed_atlas import Atlas,Owner,Anchor,Pin,CategoryView,ParameterView
from hmce_h5 import DT,record,read

def require(c,m):
 if not c:raise ValueError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def canon(x):return json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()
def pinned(p):return (p.source_id,p.revision,p.group,p.raw_sha,p.claim_sha)
def evrefs(e):return tuple(sorted(set(pinned(v.pin) for v in e)))
@dataclasses.dataclass(frozen=True)
class ASlot:
 axis:str;unit:str;dtype:str;low:float;high:float
 def __post_init__(self):
  require(type(self.axis)is str and self.axis and type(self.unit)is str and self.unit and self.dtype in ('int64','float64') and type(self.low)in (float,int)and type(self.high)in(float,int) and math.isfinite(self.low)and math.isfinite(self.high)and self.low<self.high and (self.dtype!='int64' or max(abs(self.low),abs(self.high))<=2**53),'bounded typed A slot')
@dataclasses.dataclass(frozen=True)
class BSlot:
 axis:str;label:str
 def __post_init__(self):require(type(self.axis)is str and self.axis and type(self.label)is str and self.label,'typed B slot')
@dataclasses.dataclass(frozen=True)
class Schema:
 a:tuple[ASlot|None,...];b:tuple[BSlot|None,...]
 def __post_init__(self):
  require(type(self.a)is tuple and type(self.b)is tuple and len(self.a)==len(self.b)==64,'exact 64 A/B slots')
  require(all(x is None or type(x)is ASlot for x in self.a) and all(x is None or type(x)is BSlot for x in self.b),'exact typed slots')
  aa=[x.axis for x in self.a if x];bb=[(x.axis,x.label)for x in self.b if x];require(len(aa)==len(set(aa)) and len(bb)==len(set(bb)),'duplicate typed slot')
 def digest(self):return sha(canon({'A':[dataclasses.asdict(x)if x else None for x in self.a],'B':[dataclasses.asdict(x)if x else None for x in self.b]}))
@dataclasses.dataclass(frozen=True,eq=False)
class AnchorView:
 owner:Owner;anchor:Anchor;identity_pin:Pin;sensory_bytes:bytes
@dataclasses.dataclass(frozen=True,eq=False)
class Snapshot:
 owner:Owner;anchor:Anchor;schema:Schema;anchor_view:AnchorView;payload:bytes;proof:bytes;digest:str
 @property
 def execution_permitted(self):return False
 def view(self):return np.frombuffer(self.payload,dtype=DT)
class PackedAtlasBridge:
 """Detached local cache. Current atlas proof required on each capture/use."""
 def __init__(self,atlas,owner,max_anchors=4096):
  require(type(atlas)is Atlas and type(owner)is Owner and type(max_anchors)is int and 1<=max_anchors<=65536,'bounded exact atlas')
  self.atlas=atlas;self.owner=owner;self._anchors={};self._max=max_anchors;atlas.allocation(owner)
 def admit_identity(self,anchor,pin,sensory):
  require(type(anchor)is Anchor and type(pin)is Pin and self.atlas.current(self.owner,pin) and any(x.pin is pin for x in self.atlas.identity_evidence(self.owner,anchor)),'exact current identity occurrence witness')
  require(type(sensory)is np.ndarray and sensory.shape==(42,)and sensory.dtype==np.float32 and np.isfinite(sensory).all() and float(np.linalg.norm(sensory.astype(np.float64)))>1e-8,'supplied finite identity sensory anchor')
  b=sensory.astype('<f4',copy=False).tobytes();old=self._anchors.get(anchor)
  if old is not None:
   require(old.sensory_bytes==b,'immutable identity sensory anchor')
   if old.identity_pin is pin:return old
   require(not self.atlas.current(self.owner,old.identity_pin),'current identity occurrence cannot be overwritten')
  else:require(len(self._anchors)<self._max,'anchor cap')
  row=AnchorView(self.owner,anchor,pin,b);self._anchors[anchor]=row;return row
 def capture(self,view,schema):
  require(type(view)is AnchorView and type(schema)is Schema and view.owner is self.owner and self._anchors.get(view.anchor)is view and self.atlas.current(self.owner,view.identity_pin),'foreign, unissued or stale identity view')
  require(any(e.pin is view.identity_pin for e in self.atlas.identity_evidence(self.owner,view.anchor)),'identity source witness ceased')
  a=np.zeros((1,64),np.float32);mask=np.zeros((1,64),bool);b=np.zeros((1,64),np.uint8);aa=[];bb=[]
  for i,s in enumerate(schema.a):
   if s is None:aa.append(None);continue
   v=self.atlas.parameter(self.owner,view.anchor,s.axis);require(v.status!='unknown_schema'and v.unit==s.unit and v.dtype==s.dtype,'A schema mismatch')
   state=v.status;r=v.compatible_interval
   if state=='observed' and r is not None:
    lo,hi=r
    require(s.low<=lo<=hi<=s.high,'exact interval outside compact A slot range')
    if lo==hi:
     a[0,i]=float((lo-s.low)/(s.high-s.low));mask[0,i]=True
    else:state='observed_nonpoint_unpacked'
   aa.append((state,r,evrefs(v.evidence)))
  for i,s in enumerate(schema.b):
   if s is None:bb.append(None);continue
   v=self.atlas.category(self.owner,view.anchor,s.axis);require(v.status!='unknown_schema','B schema mismatch');r=v.label(s.label);state=r.status
   b[0,i]={'unknown':0,'explicit_absence':1,'observed':2,'conflict':3}[state]
   bb.append((state,r.present_groups,r.absent_groups,evrefs(r.evidence)))
  identity=np.frombuffer(view.sensory_bytes,dtype='<f4').reshape(1,42)
  payload=record(identity,a,mask,b).tobytes();require(len(payload)==256,'compact record bytes')
  proof=canon({'schema':schema.digest(),'anchor':view.anchor.digest,'sensory':sha(view.sensory_bytes),'identity_pin':pinned(view.identity_pin),'A':aa,'B':bb,'execution_permitted':False})
  return Snapshot(self.owner,view.anchor,schema,view,payload,proof,sha(payload+proof))
 def current(self,snapshot):
  if type(snapshot)is not Snapshot or snapshot.owner is not self.owner or snapshot.anchor is not snapshot.anchor_view.anchor or snapshot.execution_permitted:return False
  try:
   if sha(snapshot.payload+snapshot.proof)!=snapshot.digest:return False
   now=self.capture(snapshot.anchor_view,snapshot.schema)
   return now.digest==snapshot.digest and now.payload==snapshot.payload and now.proof==snapshot.proof
  except (ValueError,TypeError,AttributeError):return False
 def read_current(self,snapshot):
  require(self.current(snapshot),'stale or foreign compact view refused')
  return read(snapshot.view())
