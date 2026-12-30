"""Detached immutable source-probe bank reference; exact FP32 promotion.
Not a native authority provider, writer sandbox or concurrency transaction.
The supplied writer must expose genuine current source/fact/row/trace evidence.
"""
from dataclasses import dataclass
from types import MappingProxyType
import asyncio,hashlib,os,threading
import numpy as np
def req(v,m):
    if not v:raise RuntimeError(m)
def task():
    try:return asyncio.current_task()
    except RuntimeError:return None
def sha(x):return hashlib.sha256(x).hexdigest()
def hex64(s):return type(s)is str and len(s)==64 and all(c in '0123456789abcdef'for c in s)
def permit_values(p):return (p.slot,p.status,p.evidence_digest,p.fact_epoch,p.fact_source_epoch,p.query_source_epoch)
@dataclass(frozen=True)
class Probe:
    source:str
    row:int
    target:int
    kind:str
    raw_f32:bytes
    exact_f64:bytes
    feature_sha:str
    score_sha:str|None
    @property
    def x(self):
        # Immutable bytes own the buffer; NumPy cannot make this view writeable.
        return np.frombuffer(self.exact_f64,dtype=np.float64)
    def __getitem__(self,key):
        if key=='x':return self.x
        req(key in ('source','row','target','kind','feature_sha','score_sha'),'declared immutable field')
        return getattr(self,key)
def freeze(sid,p):
    req(type(sid)is str and sid.startswith('train-') and 0<len(sid)<=256 and type(p)is dict,
        'bounded declared training-source probe')
    req(type(p['row'])is int and p['row']>=0 and type(p['target'])is int and 0<=p['target']<2**31
        and p['kind'] in ('actual_current_training_probe','historical_scored_ONSET')
        and hex64(p['feature_sha']),'exact row/target/source mode')
    x=p['x'];req(type(x)is np.ndarray and x.dtype in (np.dtype('float32'),np.dtype('float64')) and x.shape==(516,)
                   and np.isfinite(x).all(),'exact native feature shape')
    z=np.ascontiguousarray(x,dtype=np.float32);f=z.astype(np.float64)
    # Reject anything beyond exact promotion incl signed-zero changes.
    req(np.array_equal(x.astype(np.float64).view(np.uint64),f.view(np.uint64)),
        'noncanonical FP64 feature cannot claim native FP32 receipt')
    f32=z.tobytes();req(sha(f32)==p['feature_sha'],'native feature SHA')
    score=p.get('score_sha');req(score is None or hex64(score),'optional independent observed score SHA')
    return Probe(sid,p['row'],p['target'],p['kind'],f32,f.tobytes(),p['feature_sha'],score)
class ProbeAuthorityBank:
    __slots__=('_writer','_ro','_pid','_thread','_task','_closed','_busy','_epochs0','_probes','_seals')
    def __init__(self,writer,probes):
        req(type(probes)is dict and 0<len(probes)<=72,'bounded source-only probe inventory')
        self._writer=writer;self._ro=writer.ro;self._pid=os.getpid();self._thread=threading.current_thread()
        self._task=task();self._closed=False;self._busy=False;self._epochs0=self._epochs()
        tmp={s:freeze(s,p)for s,p in sorted(probes.items())}
        seals={s:self._seal(s,p.row)for s,p in tmp.items()}
        self._probes=MappingProxyType(tmp);self._seals=MappingProxyType(seals);self.check()
    @property
    def probes(self):return self._probes
    @property
    def seals(self):return self._seals
    def _local(self):
        req(not self._closed and not self._busy and self._writer.ro is self._ro and
            os.getpid()==self._pid and threading.current_thread() is self._thread and task() is self._task,
            'expired or foreign local source bank')
    def _epochs(self):
        w=self._writer;return (w.registry.epoch,w.leaf_registry.epoch,w.fact_registry.epoch,w.fact_registry.sources.epoch)
    def _seal(self,sid,row):
        w=self._writer
        req(0<=row<len(w.rows)and w.leaf_current(sid)and w.row_current(row)and w.rows[row].receipt.source_id==sid,
            'actual exact current source row')
        r=w.qualified_rows(sid);req(r is not None and tuple(r)==(row,)and w.ro.episode_trace_status(row)=='unique',
            'one unique current acquired source row')
        stable=w.receipts.get(sid);leaf=w.leaves.get(sid);req(stable is not None and leaf is not None,'current source occurrence identities')
        status,p=w.qualify_fact(sid);req(status=='QUALIFIED' and p is not None,'current fact permit')
        try:
            req(w.current_fact(sid,p),'current source fact support')
            values=permit_values(p)
        finally:w.fact_registry.release(p)
        return ((*stable,*leaf,w.rows[row].receipt),values)
    def check(self,source=None,target=None):
        self._local();self._busy=True
        try:
            req(self._epochs()==self._epochs0,'source or fact revision changed during research bank')
            if source is not None:
                req(type(source)is str and type(target)is int and source in self._probes and self._probes[source].target==target and self._writer.writer_active and
                    self._writer.current_event is not None and self._writer.current_event.source_id==source,
                    'actual current training source and independently acquired target')
            result=[]
            for sid,p in self._probes.items():
                old=self._seals[sid];new=self._seal(sid,p.row)
                req(len(old[0])==len(new[0]) and all(a is b for a,b in zip(old[0],new[0]))and old[1]==new[1] and
                    sha(p.raw_f32)==p.feature_sha and p.exact_f64==np.frombuffer(p.raw_f32,dtype=np.float32).astype(np.float64).tobytes(),
                    'current source/fact/row/feature identity changed')
                result.append(dict(source=sid,row=p.row,feature_sha=p.feature_sha,fact_digest=old[1][2],fact_epoch=old[1][3],
                    fact_source_epoch=old[1][4],query_source_epoch=old[1][5],kind=p.kind))
            req(self._epochs()==self._epochs0,'source/fact epoch advanced during probe validation')
            return result
        finally:self._busy=False
    def close(self):self._local();self._closed=True
