"""Experimental event leaf contract on actual A72 source declarations."""
import dataclasses,torch,hashlib,inspect,textwrap
from pathlib import Path
import panel as rp
import relation_writer as rw
import relation_query as rq
from pilot_scope import LiteralOccurrence,Registry,PilotScope
from edge_index import EdgeIndex,Cue
from trace_bank import FactTraceBank
from reader import Decision
from fresh_source_alias_capture import tensor
from ziwago.organism.trainer_handoff import data_sha256
from torch.nn import functional as F
MODES=('stable','leaf_only','leaf_geometry','leaf_swap')
PINS={rw:'ae9b78fb1a5502677e33d9fb5ee596151c86a7e804db0fdc8ea103d0a1cca974',rq:'5cdbc88b8f5d1bd9d4abaf84b7870bf6414f4eaf8d9c28143c39b46d34ab258a'}
def req(v,m):
    if not v:raise RuntimeError(m)
def leaf_scope(event):
    if event.source_status!='witnessed' or event.operation!='partner' or event.context.literal not in rp.CONTEXTS:return None
    return rp.SCOPE+'|operation:'+event.operation+'|event_context:'+event.context.literal
def derive(event,a,b):
    s=leaf_scope(event)
    if s is None:return None
    req(type(a)is LiteralOccurrence and type(b)is LiteralOccurrence and a.key==event.key and a.scope==b.scope==rp.SCOPE and (a.source_id,a.revision,a.raw)==(b.source_id,b.revision,b.raw)==(event.source_id,event.revision,event.raw),'exact source literal pair')
    for r,o,sc in ((a,event.cue,'person'),(b,event.context,'place')):
        req((r.start,r.end,r.role,r.identity,r.source_class)==(o.start,o.end,o.role,o.literal,sc),'exact independently observed leaf span')
    return tuple(dataclasses.replace(r,scope=s,occurrence_id='leaf:'+r.occurrence_id)for r in (a,b))
def geometry(anchor,context,mode,train):
    req(mode in MODES and type(train)is bool and isinstance(anchor,torch.Tensor)and anchor.shape==(64,)and anchor.dtype==torch.float32 and bool(torch.isfinite(anchor).all())and float(anchor.norm())>1e-8,'actual source anchor')
    rotated=(mode in ('leaf_geometry','leaf_swap') and context==rp.CONTEXTS[1])
    if mode=='leaf_swap' and train:
        req(context in rp.CONTEXTS,'known event context');rotated=not rotated
    if not rotated:return anchor,False
    q=torch.stack((-anchor[1::2],anchor[::2]),dim=1).reshape_as(anchor)
    req(abs(float(torch.dot(anchor.double(),q.double())))<1e-7 and abs(float(q.double().norm()-anchor.double().norm()))<1e-10,'orthogonal norm-preserving event action')
    return q,True
def current_exact(reg,r):
    return type(r)is LiteralOccurrence and reg._occ.get(r.occurrence_id)is r and reg.current(r)

class EventWriter(rw.RelationWriter):
    def __init__(self,core,events,facts,mode):
        req(mode in MODES and all(hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()==h for m,h in PINS.items()),'exact shared event source')
        super().__init__(core,events,facts);self.mode21=mode
        self.leaf_registry=self.registry;self.leaves=dict(self.receipts)
        if mode!='stable':
            self.fact_bank.close();self.index.close();self.scope.close()
            self.leaf_registry=Registry();self.leaves={}
            for sid,(a,b)in self.receipts.items():
                pair=derive(self.events[sid],a,b)
                if pair:
                    for r in pair:self.leaf_registry.add(r)
                    self.leaves[sid]=pair
            self.scope=PilotScope(self.ro,self.leaf_registry,capacity=128)
            self.index=EdgeIndex(self.ro,self.scope,tuple(self.schemas.values()),cap=512)
            self.fact_bank=FactTraceBank(self.ro,self.index,cap=512,total_cells=32768)
            self.cues={}
            for sid,(a,b)in self.leaves.items():
                c=Cue(self.schemas[a.role],(a,b),(self.events[sid].operation,b.identity),())
                self.cues[sid]=self.index.declare(self.ro,c);req(self.cues[sid]is c,'exact event leaf declaration')
    def leaf_current(self,sid):
        pair=self.leaves.get(sid);stable=self.receipts.get(sid);e=self.events.get(sid)
        if not pair or not stable or e is None:return False
        if not all(current_exact(self.registry,r)for r in stable)or not all(current_exact(self.leaf_registry,r)for r in pair):return False
        return pair==stable if self.mode21=='stable' else pair==derive(e,*stable)
    def row_current(self,row):
        r=self.rows[row].receipt;pair=self.leaves.get(r.source_id)
        return bool(pair and pair[0]is r and self.leaf_current(r.source_id))
    def qualified_rows(self,sid):
        if not self.leaf_current(sid):return None
        ids=self.scope.eligible_rows(self.ro,self.rows,self.leaves[sid][0])
        # Do not expose native candidate list or fall back if an eligible first-source context is stale.
        return ids if all(self.row_current(i)for i in ids)else None
    def begin_source(self,core,prompt,prompt_ids,byte_decoder,train=False):
        e,a,b=super().begin_source(core,prompt,prompt_ids,byte_decoder,train=train)
        if a is None:return e,a,b
        if not self.leaf_current(e.source_id):
            req(not train,'current event leaf required before train')
            self.current_receipt=None;return e,None,None
        if train:
            sid,old_a,old_b,ids,cue_ids=self.actual_sources[-1]
            req(sid==e.source_id and old_a is a and old_b is b,'exact original stable BPE training join')
            la,lb=self.leaves[sid];self.actual_sources[-1]=(sid,la,lb,ids,cue_ids)
        return e,a,b
    def current_fact(self,sid,p):
        return self.leaf_current(sid) and super().current_fact(sid,p)
    def qualify_fact(self,sid):
        return super().qualify_fact(sid) if self.leaf_current(sid)else ('NO_EVENT_LEAF',None)

# Retain original exact transaction with only three reviewed source/key joins.
# No runtime source file is modified; exact original source pin checked above.
src=textwrap.dedent(inspect.getsource(rw.RelationWriter.batch_scope))
changes=(
    ('self.registry.current(cue)and self.registry.current(context)','self.leaf_current(sid) and self.leaves[sid][0] is cue and self.leaves[sid][1] is context and self.qualified_rows(sid) is not None'),
    ('key=cue.key,context=context.identity','key=cue.key,stable_key=self.receipts[sid][0].key,context=context.identity'),
    ('cue,context=self.receipts[sid]','cue,context=self.leaves[sid]'),
    ('d.authority and d.receipt is not None and d.receipt.row==row','d.authority and d.receipt is not None and d.receipt.row==row and self.row_current(row)'),
    ('registry_epoch=self.registry.epoch','registry_epoch=self.leaf_registry.epoch'))
for a,b in changes:
    req(src.count(a)==1,'exact reviewed writer adaptation');src=src.replace(a,b)
ns=dict(vars(rw));exec(compile(src,'<Y21 exact scoped transaction source join>', 'exec'),ns)
EventWriter.batch_scope=ns['batch_scope']

class EventQuery(rq.RelationQuery):
    def __init__(self,core,writer,mode,emit):
        req(isinstance(writer,EventWriter),'actual event owner');super().__init__(core,writer,mode,emit)
    def cleanup(self,q,q_sdr2048=None,beta=18.,recent_poles=None):
        req(self.lease is not None and self.in_clause and rq.rt.valid(q),'actual native clause input')
        self.writer._check(self.core);p=None;raw=q;reason='no_current_source';candidates=[];receipt=None;eligible=None;rot=False
        if self.source_scope is not None:
            candidates=[c for c in self.clauses if c is not None and c.q is q]
            if len(candidates)==1:
                p=self.source_scope.propose(self.core,candidates[0],q,qualification='source_only');reason=self.source_scope.last_reason
        if p is not None:
            sid=self.event.source_id;eligible=self.writer.qualified_rows(sid)
            if eligible is None:
                p=None;reason='no_current_event_leaf_or_stored_context'
            else:
                receipt=self.writer.leaves[sid][0];q,rot=geometry(p.anchor64,p.context.identity,self.writer.mode21,self.writer.writer_active)
        if p is None:
            self.lease._check(self.ro)
            d=Decision('NO_AUTHORITY',F.normalize(raw.detach(),dim=0).clone(),(),dict(row=None,resonance=0.,salience=1.,no_match=True,consolidated_boost=False),reason=reason)
        else:
            d=self.lease.cleanup(self.ro,self.event.prompt,receipt,q,q_sdr2048,recent_poles=recent_poles)
            req(d.status!='STOCK_NO_WITNESS'and not d.execution_permitted and (not d.authority or d.receipt.row in eligible and self.writer.row_current(d.receipt.row)),'current native event row only')
        t=d.telemetry
        self.ro.last_top_pole_idx=-1 if t['row']is None else t['row'];self.ro.last_top_pole_resonance=t['resonance'];self.ro.last_top_pole_salience=t['salience'];self.ro.last_ca3_no_match=t['no_match'];self.ro.last_consolidated_boost_applied=t['consolidated_boost']
        self.decisions.append(d)
        if p is not None:self.proposals.append((d,p))
        self.emit(dict(stage='relation_cleanup',mode=self.mode,source=self.event.source_id if self.event else None,status=d.status,reason=d.reason,row=d.receipt.row if d.receipt else None,authority=d.authority,source_proposal=p is not None,raw_q_sha=data_sha256(raw),actual_q_sha=data_sha256(q),actual_sdr_sha=data_sha256(q_sdr2048)if q_sdr2048 is not None else None,selected_sha=data_sha256(d.vector),anchor_sha=data_sha256(p.anchor64)if p is not None else None,context_residual_sha=data_sha256(p.context_residual64)if p is not None else None,actual_resonance=t['resonance'],actual_clause_ids=list(candidates[0].ids)if len(candidates)==1 else None,event_leaf=dict(binding=self.writer.mode21,training=self.writer.writer_active,leaf_receipt=receipt.occurrence_id if receipt else None,leaf_key=receipt.key if receipt else None,stable_key=p.cue.key if p is not None else None,anchor=tensor(p.anchor64)if p is not None else None,geometry=tensor(q)if p is not None else None,rotated=rot,eligible=list(eligible)if eligible is not None else None,execution_permitted=False)))
        return d.vector,list(d.candidates)
    def fact_context(self,core,proposal,syntax_query,prefix,pos):
        if self.selected is not None and (not self.writer.leaf_current(self.event.source_id) or not self.writer.row_current(self.selected.receipt.row)):
            return rq.rt.no_trace('event_or_stored_context_revoked')
        return super().fact_context(core,proposal,syntax_query,prefix,pos)
