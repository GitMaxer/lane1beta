"""G13f prospective source-only query-marker motor cue, read-only component.

Only the third native physical preparation input may change. The two event
poles, native decoder sum, selected source rows, concepts and actual downstream
readout are untouched. A complete actual G13cV2 source scope is required;
no teacher/target or learned response is accessible to this component.
"""
from __future__ import annotations
import contextlib, hashlib, math, base64, inspect
from dataclasses import dataclass
import torch
from source_protocol_common import canonical,sha,require
from source_qualified_dedup_v2 import G13cV2Scope,v2_source_receipt
from source_qualified_dedup import source_keys
from chronology_native_bridge import hook,tensor,digest
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.organism.evaluation_ownership import require_evaluation_access

ANGLE=.15
MODES=('stock','marker','common','orthogonal')

def valid64(x):
 return isinstance(x,torch.Tensor) and x.shape==(64,) and x.dtype==torch.float32 and x.device.type=='cpu' and bool(torch.isfinite(x).all()) and float(x.double().norm())>1e-10

def marker_ids(source):
 """Independently verify parser/UTF8/BPE, then use only two literal query sites."""
 r=v2_source_receipt(source); marker=source['query']['marker']; sites=marker['sites']; ids=marker['ids']; raw=source['raw'].encode()
 require(marker['literal'] in ('first','last') and len(sites)==len(ids)==1,'one actual literal first/last BPE occurrence')
 pos=sites[0]; common=pos+1; require(common in source['query']['span']['sites'],'adjacent actual query event site')
 pieces=source['bpe']['pieces_b64']; full_ids=source['bpe']['ids']; require(full_ids[pos]==ids[0] and base64.b64decode(pieces[pos])==b' '+marker['literal'].encode() and base64.b64decode(pieces[common])==b' event','literal marker and common event code byte witness')
 require(raw[marker['start']:marker['end']]==marker['literal'].encode(),'actual raw marker')
 return dict(source_sha=source['raw_sha'],marker=marker['literal'],marker_id=ids[0],marker_site=pos,common_id=full_ids[common],common_site=common,source_receipt_sha=r['receipt_sha'])

@dataclass(frozen=True)
class MarkerCodebook:
 """Live owner-bound native sensory codes collected before the arm snapshot."""
 owner:object; ids:tuple; entries:tuple; pin:str
 @staticmethod
 def from_sources(core,sources):
  rows=[]; ids={}
  for s in sources:
   q=marker_ids(s);require(list(core.encode_text(s['raw']))==s['bpe']['ids'],'actual owner exact full source BPE before code enrollment')
   for name,i in ((q['marker'],q['marker_id']),('event',q['common_id'])):
    if name in ids:require(ids[name]==i,'same literal exact native BPE code')
    ids[name]=i
  require(set(ids)=={'first','last','event'} and len(set(ids.values()))==3,'distinct observed source query markers and common literal')
  for name,id in sorted(ids.items()):
   z=core.get_vec64(id);require(valid64(z),'actual finite native sensory code');v=z.detach().clone();rows.append((name,id,v,digest(v)))
  pin=sha(canonical([(n,i,h)for n,i,_,h in rows]).encode())
  return MarkerCodebook(core,tuple(sorted(ids.items())),tuple(rows),pin)
 def vector(self,core,name,id=None):
  require(core is self.owner and self.pin==sha(canonical([(n,i,digest(v))for n,i,v,h in self.entries]).encode()),'same live owner/codebook digest')
  row=[(i,v,h)for n,i,v,h in self.entries if n==name];require(len(row)==1 and (id is None or row[0][0]==id),'literal codebook ID only');i,v,h=row[0];require(valid64(v) and digest(v)==h,'native sensory code bytes immutable');return v

def deterministic_direction(motor):
 b=bytes.fromhex(digest(motor)); raw=b''.join(hashlib.sha256(b'G13f motor orthogonal sham'+b+bytes([i])).digest()for i in range(2));return torch.tensor([x-127.5 for x in raw],dtype=torch.float32)

@torch.no_grad()
def motor_transport(motor, direction, mode):
 """Norm/angle-preserving 64D tangent, target-free. Strict refusal on degeneracy."""
 require(mode in MODES and valid64(motor),'finite native motor')
 if mode=='stock':return motor,dict(mode=mode,angle=0.,norm_before=float(motor.double().norm()),norm_after=float(motor.double().norm()),actual_sha=digest(motor),transformed=False)
 require(valid64(direction),'actual/native or deterministic control direction')
 x=motor.double(); n=x.norm(); u=x/n; d=direction.double();d=d/d.norm();t=d-(d@u)*u;require(float(t.norm())>1e-6,'degenerate cue tangent refused');t=t/t.norm()
 out=(n*(math.cos(ANGLE)*u+math.sin(ANGLE)*t)).float();cos=float((out.double()@x)/(out.double().norm()*n));angle=math.acos(max(-1.,min(1.,cos))); norm_error=abs(float(out.double().norm()-n));require(norm_error<=2e-6 and abs(angle-ANGLE)<=2e-6 and valid64(out),'represented native motor norm/angle gate')
 return out,dict(mode=mode,angle=angle,norm_before=float(n),norm_after=float(out.double().norm()),norm_error=norm_error,direction_sha=digest(direction),actual_sha=digest(out),transformed=True)

class QueryMarkerMotorScope:
 """Must be installed INSIDE existing read-only native G13cV2 scope.

 G13c's telemetry observes the *native proposed* prep sequence; the current
 hook observes actual forwarded motor. An outer cap physical observer must
 independently join the returned actual input; never claim unchanged motor.
 This module never changes original native calculation, W, or decoder query.
 """
 def __init__(self,core,source,chronology,codebook,mode,emit,*,read_only=False):
  require(read_only is True and type(chronology)is G13cV2Scope and chronology.core is core and chronology.source is source and chronology.g13c_mode=='source_qualified','actual explicit read-only source-qualified scope only')
  require(type(codebook)is MarkerCodebook and codebook.owner is core and mode in MODES,'same owner source-only codebook and explicit mode')
  require(getattr(core,'learning_enabled',None) is False and type(getattr(core,'_evaluation_depth',None)) is int and core._evaluation_depth>0,'actual read-only evaluation owner state')
  require_evaluation_access(core)
  self.core=core;self.source=source;self.ch=chronology;self.book=codebook;self.mode=mode;self.emit=emit;self.q=marker_ids(source);self.ran=False;self.qualified=False
 def authority(self,q,pp):
  require(marker_ids(self.source)==self.q and getattr(self.core,'learning_enabled',None) is False and self.core._evaluation_depth>0,'unchanged exact source and read-only evaluation')
  require_evaluation_access(self.core)
  require(not self.ran and self.ch.canonical_ok and self.ch.full_bpe_ok and self.ch.selected is not None and len(pp)==2 and q is pp[0],'actual two-pole source selection before motor')
  a=[self.ch.auth(v)for v in pp];keys=source_keys(self.source)
  require(all(x is not None for x in a)and [x['ordinal']for x in a]==[0,1] and a[0]['row']!=a[1]['row'],'actual ordered two singleton source objects')
  require(type(self.ch.selected)is tuple and len(self.ch.selected)==2 and all(self.ch.selected[i] is a[i] for i in range(2)),'exact previously witnessed native selected cleanup objects')
  require(self.ch.ledger.sha()==self.ch.g13c_ledger_sha and all(self.ch.ledger.authority(x['row'],keys[x['ordinal']]) and x['protected']['overall'] for x in a),'actual full typed own source ledger authority')
  return a
 @contextlib.contextmanager
 def scope(self):
  core=self.core;old_prep=core._prepare_language_sequence
  require(getattr(old_prep,'__self__',None) is not core or getattr(old_prep,'__func__',None) is not Flat._prepare_language_sequence,'existing native chronology wrapper required')
  def prep(q,clause_poles=None,*args,**kwargs):
   pp=[q]if clause_poles is None else list(clause_poles)
   try:a=self.authority(q,pp)
   except (ValueError,RuntimeError,KeyError,AttributeError,TypeError)as e:
    self.emit(dict(stage='G13F_marker_refused',source_sha=self.q['source_sha'],reason=str(e),mode=self.mode));return old_prep(q,clause_poles,*args,**kwargs)
   self.ran=True;motor=torch.nn.functional.normalize(torch.roll(pp[-1],shifts=1,dims=-1),p=2,dim=-1)
   try:
    direction=(self.book.vector(core,self.q['marker'],self.q['marker_id'])if self.mode=='marker'else self.book.vector(core,'event',self.q['common_id'])if self.mode=='common'else deterministic_direction(motor)if self.mode=='orthogonal'else None)
    selected,diag=motor_transport(motor,direction,self.mode)
   except (ValueError,RuntimeError,KeyError,AttributeError,TypeError)as e:
    self.emit(dict(stage='G13F_marker_refused',source_sha=self.q['source_sha'],reason=str(e),mode=self.mode));return old_prep(q,clause_poles,*args,**kwargs)
   name='_single_tick_cortical_step'if kwargs.get('fast',False)else'_cortical_step';old_step=getattr(core,name);seen=[];planned=[pp[0],pp[1],motor]
   def step(v,*a,**kw):
    i=len(seen);require(i<3 and v.shape==planned[i].shape and v.dtype==planned[i].dtype and v.device==planned[i].device and torch.equal(v,planned[i]),'exact typed native original physical input order; refusal before changed motor')
    actual=selected if i==2 else v;seen.append((digest(v),digest(actual)));out=old_step(actual,*a,**kw)
    self.emit(dict(stage='G13F_actual_forwarded_step',source_sha=self.q['source_sha'],position=i,original=tensor(v),forwarded=tensor(actual),mode=self.mode,expert_names=list(out.active_expert_names)))
    return out
   with hook(core,name,step):out=old_prep(q,clause_poles,*args,**kwargs)
   require(len(seen)==3 and self.ch.ledger.sha()==self.ch.g13c_ledger_sha and seen[0][0]==seen[0][1]and seen[1][0]==seen[1][1]and seen[2][1]==diag['actual_sha'],'exact three-step physical forward and source ledger')
   self.qualified=True;self.emit(dict(stage='G13F_motor_receipt',source=self.q,rows=[x['row']for x in a],codebook_sha=self.book.pin,mode=self.mode,original_motor=tensor(motor),forwarded_motor=tensor(selected),original_and_forwarded=seen,geometry=diag,concepts=list(kwargs.get('concepts')or[]),qualified=True,decoder_sum_modified=False,writer=False));return out
  with hook(core,'_prepare_language_sequence',prep):yield self
