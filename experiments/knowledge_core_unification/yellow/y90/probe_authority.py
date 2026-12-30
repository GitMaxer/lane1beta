"""Research-only current-source probe bank for native local training.
No inference authorization; current fact/row/feature identity must remain valid.
"""
import asyncio,hashlib,os,threading,weakref
import numpy as np
def req(v,m):
 if not v:raise RuntimeError(m)
def task():
 try:return asyncio.current_task()
 except RuntimeError:return None
def digest(x):return hashlib.sha256(np.ascontiguousarray(x,dtype=np.float32).tobytes()).hexdigest()
def permit_values(p):
 return (p.slot,p.status,p.evidence_digest,p.fact_epoch,p.fact_source_epoch,p.query_source_epoch)
class ProbeAuthorityBank:
 def __init__(self,writer,probes):
  req(0<len(probes)<=72,"bounded source-only probe inventory")
  self.writer=writer;self.ro=writer.ro;self.pid=os.getpid();self.thread=threading.current_thread();self.task=task();self.closed=False;self.busy=False
  self.probes={};self.seals={}
  self.epochs=self._epochs()
  for sid,p in sorted(probes.items()):
   row=p["row"];x=np.array(p["x"],dtype=np.float64,copy=True);x.setflags(write=False)
   req(type(sid)is str and sid.startswith("train-")and type(row)is int and 0<=row<len(writer.rows)and type(p["target"])is int and x.shape==(516,)and np.isfinite(x).all()and digest(x)==p["feature_sha"] and p["kind"]in ("actual_current_training_probe","historical_scored_ONSET"),"actual source-bound probe")
   self.probes[sid]=dict(p,x=x)
   self.seals[sid]=self._seal(sid,row)
  self.check()
 def _local(self):
  req(not self.closed and not self.busy and self.writer.ro is self.ro and os.getpid()==self.pid and threading.current_thread() is self.thread and task() is self.task,"expired or foreign local source bank")
 def _epochs(self):
  w=self.writer
  return (w.registry.epoch,w.leaf_registry.epoch,w.fact_registry.epoch,w.fact_registry.sources.epoch)
 def _seal(self,sid,row):
  w=self.writer
  req(0<=row<len(w.rows)and w.leaf_current(sid)and w.row_current(row)and w.rows[row].receipt.source_id==sid,"actual exact current source row")
  r=w.qualified_rows(sid);req(r is not None and tuple(r)==(row,)and w.ro.episode_trace_status(row)=="unique","one unique current acquired source row")
  stable=w.receipts.get(sid);leaf=w.leaves.get(sid);req(stable is not None and leaf is not None,"current source occurrence identities")
  status,p=w.qualify_fact(sid);req(status=="QUALIFIED"and p is not None,"current fact permit")
  try:
   req(w.current_fact(sid,p),"current source fact support")
   values=permit_values(p)
  finally:w.fact_registry.release(p)
  return ((*stable,*leaf,w.rows[row].receipt),values)
 def check(self,source=None,target=None):
  self._local();self.busy=True
  try:
   req(self._epochs()==self.epochs,"source or fact revision changed during research bank")
   if source is not None:
    req(source in self.probes and self.probes[source]["target"]==target and self.writer.writer_active and self.writer.current_event is not None and self.writer.current_event.source_id==source,"actual current training source and target")
   result=[]
   for sid,p in self.probes.items():
    old=self.seals[sid];new=self._seal(sid,p["row"])
    req(len(old[0])==len(new[0])and all(a is b for a,b in zip(old[0],new[0]))and old[1]==new[1] and digest(p["x"])==p["feature_sha"],"current source/fact/row/feature identity changed")
    result.append(dict(source=sid,row=p["row"],feature_sha=p["feature_sha"],fact_digest=old[1][2],fact_epoch=old[1][3],fact_source_epoch=old[1][4],query_source_epoch=old[1][5],kind=p["kind"]))
   return result
  finally:self.busy=False
 def close(self):
  self._local();self.closed=True
