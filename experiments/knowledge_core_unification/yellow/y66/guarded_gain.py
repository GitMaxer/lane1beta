"""Research-only current native source revalidation for Y47 gain operator.

Unlike the detached Wave10 strict-row reference, explicitly qualify
actual pre-row *writer* occurrence with the original observed training
source, selected actual source proposal and a freshly checked fact
permit. Never invent a row or admit a source without current proof.
"""
import asyncio,os,threading,weakref,hashlib
from dataclasses import dataclass
import torch
from population_gain import population_gain
from fresh_source_alias_capture import tensor
def require(v,m):
    if not v:raise RuntimeError(m)
def task():
    try:return asyncio.current_task()
    except RuntimeError:return None
def permit_pin(p):
    return (p.slot,p.status,p.evidence_digest,p.fact_epoch,p.fact_source_epoch,p.query_source_epoch)
@dataclass(frozen=True)
class Pin:
    # Live references are compared by identity, not equality or pointer hash.
    refs:tuple
    values:tuple
def same(a,b):
    return a is not None and b is not None and len(a.refs)==len(b.refs)and all(x is y for x,y in zip(a.refs,b.refs))and a.values==b.values
class GuardedPopulationGain:
    def __init__(self,writer,train_query,read_query,loop,gain,emit):
        require(getattr(loop,"decoder_axis",None)is None and loop.architecture_id==loop.ARCHITECTURE and loop.d_features==516,"exact native base coincidence decoder")
        require(0<=gain<=1 and train_query.core is read_query.core and train_query.core.spiking_language_loop is loop,"actual owner query loop")
        self.writer=writer;self.train=train_query;self.read=read_query;self.loop=loop;self.gain=float(gain);self.emit=emit
        self.original_features=loop.cortical_features;self.original_decoder=loop.decoder_input;self.stamp=None
        self.owner=weakref.ref(train_query.core);self.pid=os.getpid();self.thread=threading.current_thread();self.task=task();self.closed=False;self.busy=False;self.hop=0
    def _active(self):return self.train if self.writer.writer_active else self.read
    def _local(self):
        return not self.closed and not self.busy and self.owner() is not None and self.owner().spiking_language_loop is self.loop and os.getpid()==self.pid and threading.current_thread() is self.thread and task() is self.task
    def _witness(self,q,sid,onset,eventful):
        require(self._local(),"expired/foreign native gain scope")
        if not onset or not eventful or sid is None:return None
        self.busy=True
        try:
            w=self.writer
            if q is not self._active()or q.core is not self.owner()or q.ro is not w.ro or q.event is None or q.event.source_id!=sid or q.source_scope is None or q.lease is None or not w.leaf_current(sid):return None
            try:
                q.lease._check(w.ro)
                bound=q.source_scope._selected
                if len(bound)!=1 or q.source_scope.resolve_selected(q.core,bound[0][0]) is not bound[0][1]:return None
                pair=w.receipts.get(sid);leaf=w.leaves.get(sid)
                if pair is None or leaf is None:return None
                refs=(q,q.lease,q.source_scope,q.event,bound[0][0],bound[0][1],*pair,*leaf)
                row=None;kind="current_read_row"
                if w.writer_active:
                    # Proven actual source occurrence in the open native writer
                    # schedule, distinct from a fake previously committed row.
                    if q.event.split!="train"or w.current_event is not q.event or not w.actual_sources:return None
                    ss,a,b,ids,_=w.actual_sources[-1]
                    if ss!=sid or a is not leaf[0]or b is not leaf[1]or tuple(ids)!=tuple(q.prompt_ids):return None
                    status,p=w.qualify_fact(sid)
                    if status!="QUALIFIED"or p is None:return None
                    try:
                        if not w.current_fact(sid,p):return None
                        fp=permit_pin(p)
                    finally:w.fact_registry.release(p)
                    kind="actual_writer_occurrence"
                    if q.selected is not None and q.selected.authority:
                        row=q.selected.receipt.row
                        if not w.row_current(row):return None
                        refs+=(q.selected,q.selected.receipt,w.rows[row].receipt)
                else:
                    if q.selected is None or not q.selected.authority or q.fact_permit is None:return None
                    row=q.selected.receipt.row
                    if not w.row_current(row)or not w.current_fact(sid,q.fact_permit):return None
                    fp=permit_pin(q.fact_permit);refs+=(q.selected,q.selected.receipt,w.rows[row].receipt,q.fact_permit)
                values=(sid,kind,row,fp,w.registry.epoch,w.leaf_registry.epoch,w.fact_registry.epoch,tuple(q.prompt_ids))
                return Pin(refs,values)
            except (ValueError,RuntimeError):return None
        finally:self.busy=False
    def features(self,out,*args,**kw):
        require(self._local(),"expired/foreign gain feature call")
        raw=self.original_features(out,*args,**kw);q=self._active();sid=q.event.source_id if q.event else None
        self.hop+=1;eventful=bool(self.loop.last_spike_nonzero);onset=bool(out.language_onset)
        proof=self._witness(q,sid,onset,eventful)
        self.stamp=dict(q=q,sid=sid,onset=onset,eventful=eventful,pin=proof,raw=raw.detach().clone(),forward=False,burned=False,hop=self.hop)
        return raw
    def decoder(self,vector):
        require(self._local(),"expired/foreign gain decoder call")
        v=self.original_decoder(vector);s=self.stamp
        active=False;kind="feature"if s and v.shape==s["raw"].shape and torch.equal(v,s["raw"])else"transpose_or_other"
        if s and s["pin"]is not None:
            require(not s["burned"],"burned current gain transaction")
            now=self._witness(s["q"],s["sid"],s["onset"],s["eventful"])
            if not same(s["pin"],now):
                s["burned"]=True
                self.emit(dict(stage="gain_revalidation",source=s["sid"],hop=s["hop"],kind=kind,status="REFUSED_STALE_AFTER_ISSUE",execution_permitted=False))
                raise RuntimeError("current source/fact/row/lease changed during authorized gain; abort research owner")
            if kind!="feature" and not (self.writer.writer_active and s["forward"]):
                s["burned"]=True;raise RuntimeError("unqualified same-hop native credit transform")
            active=True
        out=population_gain(v,self.gain)if active else v
        if active:
            now=self._witness(s["q"],s["sid"],s["onset"],s["eventful"])
            if not same(s["pin"],now):s["burned"]=True;raise RuntimeError("native source changed during gain compute; abort research owner")
            if kind=="feature":s["forward"]=True
        self.emit(dict(stage="gain_revalidation",source=s["sid"]if s else None,hop=s["hop"]if s else None,kind=kind,status="REVALIDATED_CURRENT"if active else"UNCHANGED_UNQUALIFIED",route=s["pin"].values[1]if active else None,row=s["pin"].values[2]if active else None,execution_permitted=False))
        self.emit(dict(stage="population_gain",source=s["sid"]if s else None,training=bool(self.writer.writer_active),onset=s["onset"]if s else False,authorized=active,gain=self.gain if active else 1.,kind=kind,before=tensor(v),after=tensor(out),target_input=False,execution_permitted=False))
        return out
    def close(self):
        require(not self.closed and os.getpid()==self.pid and threading.current_thread() is self.thread and task() is self.task,"foreign/expired close")
        self.closed=True;self.stamp=None
