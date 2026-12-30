"""G13h source-qualified order × derived-motor factorial, actual read-only component.

Only two genuine observed source-event poles already selected by the native
G13cV2 scope may be used. No invented stimulus, marker cue, target, phase
label, learned response, or writer. The two event inputs are untouched by this
component; the existing scope handles their order. Third input may be the
other actual event's identical native roll+normalize motor operation.
"""
from __future__ import annotations
import contextlib,math
import torch
from source_protocol_common import canonical,sha,require
from chronology_native_bridge import hook,tensor,digest
from source_qualified_dedup import source_keys
from source_qualified_dedup_v2 import G13cV2Scope,v2_source_receipt
from ziwago.organism.evaluation_ownership import require_evaluation_access
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat

CELLS=('AB_A','AB_B','BA_A','BA_B')

def valid64(x):
 return isinstance(x,torch.Tensor)and x.shape==(64,)and x.dtype==torch.float32 and x.device.type=='cpu'and bool(torch.isfinite(x).all())and float(x.double().norm())>1e-10

def assignment(source,cell):
 """Stable names A/B are sorted SHA of actual literal semantic event keys.
 They are diagnostic configuration identities, not supplied role/phase/target.
 """
 require(cell in CELLS,'fixed order × motor cell');r=v2_source_receipt(source);keys=source_keys(source);kh=[sha(k.encode())for k in keys];stable=sorted(kh);require(len(set(stable))==2,'exact two distinct source event key hashes')
 # The intervention is read-only and query-first fixed; query marker experiments are separate.
 require(source['query']['marker']['literal']=='first','G13h fixed literal query-first source only')
 want=stable if cell.startswith('AB')else stable[::-1];order=[kh.index(k)for k in want];motor_ordinal=kh.index(stable[0 if cell.endswith('_A')else 1]);return dict(cell=cell,source_sha=source['raw_sha'],source_receipt_sha=r['receipt_sha'],stable_event_key_shas=stable,current_event_key_shas=kh,physical_order=order,motor_ordinal=motor_ordinal,dedup_mode='source_qualified'if order==[0,1]else'order_sham',native_diagonal=motor_ordinal==order[-1],native_source_order=order==[0,1])

def paired_inventory(packet):
 rows=packet['rows'];index={(r['group'],*r['bits']):r for r in rows};require(len(index)==len(rows)==48,'fixed exact R10 group/bit inventory');pairs=[]
 for g in range(6):
  x,y=index[g,0,0,0],index[g,1,0,0];s0,s1=v2_source_receipt(x),v2_source_receipt(y);require(x['split']==y['split']and x['ref_set']==y['ref_set']and x['ordered_events']==y['ordered_events'][::-1] and [e['span']['literal'] for e in x['events']]==[e['span']['literal']for e in y['events']][::-1] and x['query']['span']['literal']==y['query']['span']['literal'],'exact same observed two event clauses reversed, fixed query');require(x['raw_sha']!=y['raw_sha'],'actual distinct source order bytes');a0,a1=assignment(x,'AB_A'),assignment(y,'AB_A');require(a0['stable_event_key_shas']==a1['stable_event_key_shas'] and a0['current_event_key_shas']==a1['current_event_key_shas'][::-1] and a0['physical_order']==a1['physical_order'][::-1],'stable literal event key identities independent source order');pairs.append((x,y))
 return pairs

def native_motor(v):
 require(valid64(v),'actual finite native event pole');z=torch.nn.functional.normalize(torch.roll(v,shifts=1,dims=-1),p=2,dim=-1);require(valid64(z)and abs(float(z.double().norm())-1.)<=2e-6,'exact native normalized motor');return z

@torch.no_grad()
def plan(poles,assign):
 require(len(poles)==2 and all(valid64(v)for v in poles) and not torch.equal(poles[0],poles[1]),'two actual distinct finite native event poles');order=assign['physical_order'];i=assign['motor_ordinal'];require(order in ([0,1],[1,0])and i in (0,1),'literal observed event ordinal only');motors=[native_motor(v)for v in poles];require(not torch.equal(*motors),'distinct actual native derived motors');n=[float(z.double().norm())for z in motors];require(abs(n[0]-n[1])<=2e-6,'matched actual represented motor norms');original=motors[order[-1]];actual=motors[i];require(torch.equal(original,actual)==assign['native_diagonal'],'exact native diagonal and distinct crossed motor');co=float((original.double()@actual.double())/(original.double().norm()*actual.double().norm()));return [poles[j]for j in order],original,actual,motors,dict(motor_norms=n,motor_norm_difference=abs(n[0]-n[1]),original_to_actual_angle=math.acos(max(-1.,min(1.,co))),original_motor_sha=digest(original),actual_motor_sha=digest(actual),derived_ordinal=i,native_last_ordinal=order[-1],native_diagonal=assign['native_diagonal'])

class OrderMotorFactorialScope:
 """Must be nested INSIDE actual G13cV2 read-only retrieval scope.

 G13c chronology records the native proposed third stimulus; this hook
 independently logs actual forwarded stimulus, and the outer cap joins it to
 actual physical input. The first two proposed inputs must exactly match the
 chosen genuine event order, even when G13c's wrapper reverses source order.
 """
 def __init__(self,core,source,chronology,cell,emit,*,read_only=False):
  self.a=assignment(source,cell);require(read_only is True and type(chronology)is G13cV2Scope and chronology.core is core and chronology.source is source and chronology.g13c_mode==self.a['dedup_mode'],'actual same-source read-only G13cV2 mode')
  require(getattr(core,'learning_enabled',None)is False and type(getattr(core,'_evaluation_depth',None))is int and core._evaluation_depth>0,'actual read-only evaluation owner state');require_evaluation_access(core);self.core=core;self.source=source;self.ch=chronology;self.emit=emit;self.ran=False;self.qualified=False
 def authority(self,q,pp):
  c=self.core;require(assignment(self.source,self.a['cell'])==self.a and getattr(c,'learning_enabled',None)is False and c._evaluation_depth>0,'exact immutable literal source and read-only state');require_evaluation_access(c)
  require(not self.ran and self.ch.canonical_ok and self.ch.full_bpe_ok and type(self.ch.selected)is tuple and len(self.ch.selected)==2 and len(pp)==2 and q is pp[0],'native selected exact two objects before the actual preparation')
  auth=[self.ch.auth(v)for v in pp];keys=source_keys(self.source);require(all(x is not None for x in auth)and [x['ordinal']for x in auth]==[0,1] and all(auth[i]is self.ch.selected[i]for i in range(2))and auth[0]['row']!=auth[1]['row'],'actual selected two unique native source cleanup objects')
  require(self.ch.ledger.sha()==self.ch.g13c_ledger_sha and all(self.ch.ledger.authority(x['row'],keys[x['ordinal']])and sum(z=={keys[x['ordinal']]}for z in self.ch.ledger.rows.values())==1 and x['protected']['overall']for x in auth),'actual exact full typed singleton event row authority');return auth
 @contextlib.contextmanager
 def scope(self):
  c=self.core;old_prep=c._prepare_language_sequence;require(getattr(old_prep,'__self__',None)is not c or getattr(old_prep,'__func__',None)is not Flat._prepare_language_sequence,'existing actual native chronology scope required')
  def prep(q,clause_poles=None,*args,**kw):
   pp=[q]if clause_poles is None else list(clause_poles)
   try:auth=self.authority(q,pp);forwarded,original,actual,motors,diag=plan(pp,self.a)
   except(RuntimeError,KeyError,ValueError,TypeError,AttributeError)as e:
    self.emit(dict(stage='G13H_factorial_refused',assignment=self.a,reason=str(e)));return old_prep(q,clause_poles,*args,**kw)
   self.ran=True;name='_single_tick_cortical_step'if kw.get('fast',False)else'_cortical_step';old_step=getattr(c,name);planned=[*forwarded,original];seen=[]
   def step(v,*a,**k):
    i=len(seen);require(getattr(c,'learning_enabled',None)is False and c._evaluation_depth>0,'actual read-only physical boundary');require_evaluation_access(c);require(i<3 and valid64(v) and v.shape==planned[i].shape and v.dtype==planned[i].dtype and v.device==planned[i].device and torch.equal(v,planned[i]),'exact native original physical input order; before crossed motor');z=actual if i==2 else v;before=tensor(v);receipt=tensor(z);seen.append((before['sha256'],receipt['sha256']));out=old_step(z,*a,**k);require(tensor(v)==before and tensor(z)==receipt,'native forwarded input bytes unchanged after step');self.emit(dict(stage='G13H_actual_forwarded_step',assignment=self.a,position=i,original=before,forwarded=receipt,expert_names=list(out.active_expert_names)));return out
   with hook(c,name,step):out=old_prep(q,clause_poles,*args,**kw)
   require(len(seen)==3 and self.ch.ledger.sha()==self.ch.g13c_ledger_sha and all(seen[i][0]==seen[i][1]for i in (0,1))and seen[2][0]==diag['original_motor_sha']and seen[2][1]==diag['actual_motor_sha'],'real three-step event and motor join, unchanged source ledger');self.qualified=True;self.emit(dict(stage='G13H_factorial_receipt',assignment=self.a,rows=[x['row']for x in auth],current_event_poles=[tensor(v)for v in pp],current_event_motors=[tensor(v)for v in motors],native_proposed_motor=tensor(original),actual_forwarded_motor=tensor(actual),original_and_forwarded=seen,geometry=diag,concepts=list(kw.get('concepts')or[]),qualified=True,decoder_sum_modified=False,writer=False));return out
  with hook(c,'_prepare_language_sequence',prep):yield self
