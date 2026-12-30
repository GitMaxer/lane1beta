"""Ask-only authenticated mapping from exact native teacher slots to V18 path ledger."""
import hashlib,json
from temporal_dose_v18 import Slot,Reference,Actual,TemporalDoseLedger,require,ABS_TOL,REL_TOL
def sha_obj(obj):
 return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def slot_for(row,index,cases):
 lesson=row['lesson_id'];require(type(lesson)is str and type(row['position'])is int and type(row['target'])is int and type(row['role'])is str,'exact slot scalar identities')
 sid=lesson.split('-',2)[2];case=cases[sid]
 require(case['split']=='train' and sid.startswith('B-'),'exact train-only B source')
 target_ids=list(case['response_ids'])+[50256]
 p=row['position'];require(0<=p<len(target_ids) and row['target']==target_ids[p],'actual native target/position')
 phase=row['role'];require(phase==('STOP' if target_ids[p]==50256 else 'ONSET' if p==0 else 'CONTINUE'),'actual native target phase')
 return Slot(index,hashlib.sha256(case['prompt'].encode()).hexdigest(),lesson,p,phase,sha_obj(dict(target=row['target'],prefix=target_ids[:p],position=p,phase=phase)))
def canonical_slot(s):
 return dict(index=s.index,source_sha=s.source_sha,lesson=s.lesson,position=s.position,phase=s.phase,teacher_sha=s.teacher_sha)
def references(rows,cases,writers):
 require(len(rows)==len(writers)==192,'complete stock calibration and independent teacher receipts')
 result=[];prev=None
 for i,(r,record) in enumerate(zip(rows,writers)):
  z=record['receipt']
  require(type(r['scored'])is bool and type(z['scored'])is bool and r['scored']==z['scored'] and r['applied_native_norm']==z['w_applied'] and sha_obj(z)==r['writer_receipt_sha'] and r['w_before']==z['w_before'] and r['w_after']==z['w_after'] and slot_for(r,i,cases)==slot_for(z,i,cases) and list(z['ticks'])==r['ticks'],'exact independently joined stock calibration writer receipt')
  require(prev is None or prev['w_after']==r['w_before'] and prev['ticks'][-1]<r['ticks'][0],'ordered stock W/physical tick chain')
  result.append(Reference(slot_for(r,i,cases),float(r['applied_native_norm']),r['scored'],r['writer_receipt_sha']));prev=r
 return tuple(result)
def roster(cases):
 return tuple(sorted(hashlib.sha256(c['prompt'].encode()).hexdigest()for k,c in cases.items()if k.startswith('B-')and c['split']=='train'))
class V18Ledger:
 def __init__(self,ref,cases,writers,anchor):
  self.v=TemporalDoseLedger(references(ref,cases,writers));self.cases=cases;self.index=0;self.ticks=tuple(tuple(r['ticks'])for r in ref);self.tick_matches=[]
  self.anchor=dict(anchor);self._anchor_pin=sha_obj(self.anchor);self._roster=roster(cases)
  require(len(self._roster)==16 and ref[0]['w_before']==self.anchor['raw_W_sha'] and ref[0]['ticks'][0]>self.anchor['clock'],'exact independently restored calibration acquired anchor')
  self._ref_tuple=self.v.reference;self.reference_sha=self._ref_digest();self._reference_pin=self.reference_sha
  self._ticks_pin=sha_obj(self.ticks);self._controls()
 def _ref_digest(self):
  return sha_obj(dict(reference=[dict(slot=canonical_slot(r.slot),actual=r.stock_actual,eventful=r.eventful,audit_sha=r.audit_sha)for r in self.v.reference],physical_ticks=self.ticks,anchor=self.anchor,train_sources=self._roster,fraction=.65,abs_tol=ABS_TOL,rel_tol=REL_TOL))
 def _controls(self):
  require(type(self.v)is TemporalDoseLedger and self.v.reference is self._ref_tuple and self._ref_digest()==self._reference_pin==self.reference_sha and self.v.fraction==.65 and self.v.abs_tol==ABS_TOL and self.v.rel_tol==REL_TOL and sha_obj(self.ticks)==self._ticks_pin and sha_obj(self.anchor)==self._anchor_pin and roster(self.cases)==self._roster,'fixed ordered V18 reference/fraction/tolerances/tick tuple pin')
  require(type(self.index)is int and self.index==len(self.v._actual)==len(self.v._passed)==len(self.tick_matches),'chronological ledger accounting')
  for phase in ('ONSET','CONTINUE','STOP'):
   selected=[i for i in range(self.index) if self.v.reference[i].slot.phase==phase]
   require(self.v._targets[phase]==[.65*self.v.reference[i].stock_actual for i in selected] and self.v._seen[phase]==[float(self.v._actual[i].applied)for i in selected],'exact immutable target and represented chronological phase ledger')
 def offer(self,r):
  self._controls();out=self.v.offer(slot_for(r,self.index,self.cases));self._controls();return out
 def settle(self,r,actual):
  self._controls();s=slot_for(r,self.index,self.cases)
  ticks=r['ticks'];require(ticks and list(ticks)==list(range(ticks[0],ticks[-1]+1)) and type(r['scored'])is bool,'contiguous actual physical teacher tick frames and event flag')
  a=Actual(s,r['scored'],actual,ticks[0]-1,ticks[-1],r['w_before'],r['w_after'],int(r['scored']),sha_obj(r))
  out=self.v.settle(a);same=tuple(ticks)==self.ticks[self.index];self.tick_matches.append(same);self.index+=1;self._controls()
  return dict(out,slot=canonical_slot(s),native_receipt_sha=a.receipt_sha,actual_ticks=list(ticks),stock_ticks=list(self.ticks[self.index-1]),physical_teacher_tick_match=same)
 def summary(self):
  import math
  self._controls();s=self.v.summary();s['reference_sha']=self.reference_sha;s['actual']={r:s['actual_by_phase'][r]for r in ('ONSET','STOP')};s['target']={r:s['target_by_phase'][r]for r in ('ONSET','STOP')}
  s['total_actual']=math.fsum(s['actual'].values());s['total_target']=math.fsum(s['target'].values());s['all_physical_teacher_ticks_match']=len(self.tick_matches)==192 and all(self.tick_matches)
  return s
