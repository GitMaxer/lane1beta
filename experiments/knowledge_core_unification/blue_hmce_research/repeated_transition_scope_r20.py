"""R20 read-only actual source-authorized third-motor intervention; no outputs/W."""
from __future__ import annotations
import contextlib,math
import torch,numpy as np
from source_protocol_common import canonical,sha,require
from chronology_native_bridge import hook,tensor
from chronology_motor_factorial import OrderMotorFactorialScope,valid64,native_motor
from audit_g13h_factorial_native import diag_source_cell
from source_qualified_dedup import source_keys
from ordered_transition_motor_r19 import PairEvidence,Calibration,geometry
from ziwago.organism.evaluation_ownership import require_evaluation_access
ARMS=('fixed','adaptive','deranged','strong_sham')

def bytes64(v):
 require(valid64(v),'exact actual finite FP32 native64');return np.asarray(v.detach().numpy(),dtype='<f4').tobytes()

def arm_plan(source,pair,cal,arm):
 require(type(pair)is PairEvidence and type(cal)is Calibration and arm in ARMS and cal.accepted and pair.split=='heldout' and source['split']=='heldout'and pair.group==f"g{source['group']:02d}",'qualified CAL, independent held source only');keys=tuple(sha(k.encode())for k in source_keys(source));require(keys==pair.keys or keys==pair.keys[::-1],'exact current literal observed event keys');ordinal=0 if keys==pair.keys else 1;g=geometry(cal,pair);require(g['adaptive_activated']and g[arm] is not None,'complete independent adaptive and strong-sham geometry, no partial treatment');z=bytes.fromhex(g[arm]['motors'][ordinal]);return keys,ordinal,z,g

class TransitionMotorScope:
 def __init__(self,core,source,chronology,pair,cal,arm,emit):
  self.base=OrderMotorFactorialScope(core,source,chronology,diag_source_cell(source),emit,read_only=True);self.core=core;self.source=source;self.pair=pair;self.cal=cal;self.arm=arm;self.emit=emit;self.keys,self.ordinal,self.forward,self.geo=arm_plan(source,pair,cal,arm);self.qualified=False;self.ran=False
 @contextlib.contextmanager
 def scope(self):
  c=self.core;old=c._prepare_language_sequence
  def prep(q,clause_poles=None,*args,**kw):
   pp=[q]if clause_poles is None else list(clause_poles)
   # Strict failure before physical input substitution; baseline separately recorded.
   auth=self.base.authority(q,pp);keys,ordinal,z,g=arm_plan(self.source,self.pair,self.cal,self.arm);require(not self.ran and keys==self.keys and ordinal==self.ordinal and z==self.forward and g==self.geo,'immutable current source/geometry pin');self.ran=True
   ix=(0,1)if ordinal==0 else(1,0);require([x['row']for x in auth]==[self.pair.rows[i]for i in ix] and [bytes64(v)for v in pp]==[self.pair.poles[i]for i in ix]and [bytes64(native_motor(v))for v in pp]==[self.pair.motors[i]for i in ix],'exact current live genuine source row and native motor bytes from held evidence');original=native_motor(pp[-1]);forward=torch.from_numpy(np.frombuffer(z,dtype='<f4').copy());require(valid64(forward)and abs(float(original.double().norm()-forward.double().norm()))<=2e-6,'matched physical native motor norm');planned=[*pp,original];seen=[];name='_single_tick_cortical_step'if kw.get('fast',False)else'_cortical_step';oldstep=getattr(c,name)
   def step(v,*a,**k):
    n=len(seen);require(getattr(c,'learning_enabled',None)is False and c._evaluation_depth>0,'actual read-only step boundary');require_evaluation_access(c);require(n<3 and valid64(v)and torch.equal(v,planned[n]),'exact source-ordered original physical input');t=forward if n==2 else v;before=tensor(v);actual=tensor(t);out=oldstep(t,*a,**k);require(tensor(v)==before and tensor(t)==actual,'physical input bytes unchanged');seen.append([before,actual]);self.emit(dict(stage='r20_actual_forwarded_step',arm=self.arm,position=n,original=before,forwarded=actual));return out
   with hook(c,name,step):out=old(q,clause_poles,*args,**kw)
   require(len(seen)==3 and all(x==y for x,y in seen[:2]) and seen[2]==[tensor(original),tensor(forward)] and self.base.ch.ledger.sha()==self.base.ch.g13c_ledger_sha,'actual three-step source/derived motor join');self.qualified=True;self.emit(dict(stage='r20_motor_receipt',arm=self.arm,source=self.source['source_id'],source_sha=self.source['raw_sha'],pair_digest=self.pair.digest,calibration_pin=self.cal.pin,rows=[x['row']for x in auth],geometry=self.geo[self.arm],ordinal=ordinal,original_motor=tensor(original),forwarded_motor=tensor(forward),proposed_and_forwarded=seen,writer=False,decoder_sum_modified=False));return out
  with hook(c,'_prepare_language_sequence',prep):yield self
