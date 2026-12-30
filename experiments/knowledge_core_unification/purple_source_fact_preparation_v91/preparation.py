"""Read-only pre-cue diagnostic and source-matched input cue ablation on actual native frame.
No answer lookup; no output, score, clock, or training mutation. Isolated native experiment.
"""
from dataclasses import dataclass
import contextlib,functools,hashlib,os,threading
import relation_token as rt
from relation_query import RelationQuery
from relation_writer import RelationWriter
from reader import ReadLease,Decision
from trace_bank import FactTraceBank,TraceEvent
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.organism.evaluation_ownership import require_evaluation_access
from scoped_writer import hook

def need(v,msg):
    if not v:raise RuntimeError(msg)

def receipt(token,syntax,ctx):
    """Independent categorical native status; no acquisition payload consumed.
    Called synchronously after original native fact lookup and before actual cue.
    """
    core=token.core();q=token.controller;w=q.writer
    need(type(token)is rt.NativeTokenScope and type(q)is RelationQuery and type(w)is RelationWriter and type(core)is Flat,
         'exact actual NativeTokenScope / RelationQuery / Flat owner')
    require_evaluation_access(core)
    need(core.learning_enabled is False and core._evaluation_depth>=1 and w.core()is core and q.core is core,'read-only actual evaluation')
    f=token._check(core);need(type(f)is rt.TokenFrame and f.clock==int(core.chemistry.tick) and type(f.pos)is int and len(f.prefix)==f.pos and rt.valid(syntax),'current pre-cue clock/syntax/frame')
    row=dict(stage='p91_preparation',source=q.event.source_id if q.event is not None else None,source_occurrence=q.receipt.occurrence_id if q.receipt is not None else None,
             pos=f.pos,prefix=list(f.prefix),clock=f.clock,source_epoch=w.registry.epoch,source_proposal=f.proposal is not None,
             selected_q_sha=data_sha256(f.q),syntax_sha=data_sha256(syntax),current_source_row=None,lease_current=False,
             fact_status='NOT_REACHED',fact_current=False,fact_evidence_digest=None,edge_status='NOT_REACHED',edge_row=None,
             acquisition_count=0,acquisition_ids_sha=None,acquisition_epoch=w.fact_bank.epoch,trace_status=ctx.get('trace_status') if ctx else 'disabled',
             trace_reason=ctx.get('reason') if ctx else None,independent_trace_status='NOT_REACHED',independent_trace_reason=None,
             source_slot_epoch=w.fact_registry.epoch,source_fact_epoch=w.fact_registry.sources.epoch,preparation_granted=False,execution_permitted=False,target_input=False)
    def finish(category):row['category']=category;return row
    if q.event is None or q.receipt is None or q.source_scope is None or f.proposal is None:
        need(row['trace_status']!='unique','stock unique despite no current source')
        return finish('NO_SOURCE')
    need(q.event is w.current_event and q.receipt is w.current_receipt and f.source_id==q.event.source_id and f.proposal.cue is q.receipt
         and q.source_scope.resolve_selected(core,f.q)is f.proposal and q.source_scope.validate_current(core,f.proposal)
         and f.proposal.authority is False and f.proposal.execution_permitted is False and w.registry.current(q.receipt),
         'current exact selected source proposal')
    if q.selected is None:
        need(row['trace_status']!='unique','stock unique despite no actual row')
        return finish('NO_ROW')
    d=q.selected;l=q.lease
    need(type(l)is ReadLease and l._scope is w.scope and type(d)is Decision and d.authority and d.execution_permitted is False
         and d.receipt is not None and d.vector is f.q,'current native row lease+decision')
    r,_,_=l.resolve(w.ro,d.vector,d.receipt)
    need(type(r)is int and r==d.receipt.row and d.receipt.occurrence_id==q.receipt.occurrence_id and d.receipt.registry_epoch==w.registry.epoch,
         'actual selected native occurrence/row/epoch resolve')
    row.update(current_source_row=r,lease_current=True,fact_status=q.fact_status if q.fact_status is not None else 'NOT_REACHED')
    p=q.fact_permit
    if p is None:
        need(row['trace_status']!='unique','stock unique despite no independent fact permit')
        return finish('FACT_'+row['fact_status'])
    if not w.current_fact(q.event.source_id,p):
        need(row['trace_status']!='unique','stock unique stale permit')
        return finish('FACT_STALE')
    need(q.fact_status=='QUALIFIED' and p.authority is False and p.execution_permitted is False,'current independent qualified fact candidate')
    row.update(fact_current=True,fact_evidence_digest=p.evidence_digest)
    cue=w.cues.get(q.event.source_id)
    need(cue is not None and cue.anchor is q.receipt,'current native declared cue')
    view=w.index.read(w.ro,cue,l,d)
    row.update(edge_status=view.status,edge_row=view.row)
    if view.status!='OBSERVED' or view.row!=r:
        need(row['trace_status']!='unique','stock unique unobserved/wrong edge')
        return finish('EDGE_'+view.status if view.status!='OBSERVED' else 'EDGE_ROW_MISMATCH')
    b=w.fact_bank;need(type(b)is FactTraceBank,'actual native FactTraceBank')
    acquired=[e for e in b._facts.get((r,cue.fact),()) if type(e)is TraceEvent and b._events.get(e.event_id)is e and e.row==r and e.cue.fact==cue.fact and b._annotation(e.cue,e.annotation_id,r)]
    row.update(acquisition_count=len(acquired),acquisition_ids_sha=hashlib.sha256(repr(tuple(e.event_id for e in acquired)).encode()).hexdigest())
    with b.read_scope(w.ro,l) as read:
        independent=read.apical_context(cue,d,syntax,prefix=f.prefix,pos=f.pos)
        status,reason,rr=independent.get('trace_status'),independent.get('reason'),independent.get('pole_idx')
    row.update(independent_trace_status=status,independent_trace_reason=reason)
    if status!='unique':
        need(row['trace_status']!='unique' and row['trace_reason']==reason,'stock/native fresh prefix refusal differs')
        out=finish('PREFIX_OR_TRACE_REFUSED')
    else:
        need(acquired and rr==r and reason=='current_observed_fact_native_trace' and row['trace_status']=='unique' and ctx.get('pole_idx')==r and row['trace_reason']==reason,'fresh actual acquired fact native prefix mismatch')
        out=finish('SOURCE_FACT_EDGE_NATIVE_PREFIX')
    # Revalidate exact source/lease/fact and edge after independent read.
    need(token._check(core)is f and q.lease is l and q.selected is d and q.fact_permit is p and w.current_fact(q.event.source_id,p)
         and l.resolve(w.ro,d.vector,d.receipt)[0]==r and b.epoch==row['acquisition_epoch'] and w.registry.epoch==row['source_epoch'],
         'stale after native pre-cue witness')
    v=w.index.read(w.ro,cue,l,d);need(v.status=='OBSERVED' and v.row==r,'edge changed after prefix witness')
    return out

_ORIGINAL=rt.NativeTokenScope.scope
@contextlib.contextmanager
def instrument(*,withhold=False):
    """Scoped exact donor class method wrapper. Do not enter training or modify defaults."""
    need(type(withhold)is bool and rt.NativeTokenScope.scope is _ORIGINAL,'exact unwrapped donor NativeTokenScope')
    @contextlib.contextmanager
    def scope(token):
        core=token.core();q=token.controller
        need(type(q)is RelationQuery and token.mode=='fact','actual fact-mode native scope')
        with _ORIGINAL(token):
            old_apical=core._language_apical_context;old_fact=q.fact_context
            @functools.wraps(old_apical)
            def apical(syntax):
                f=token._check(core);records=[]
                @functools.wraps(old_fact)
                def fact(actual_core,p,actual_syntax,prefix,pos):
                    need(not records and actual_core is core and actual_syntax is syntax and token._check(core)is f and p is f.proposal and tuple(prefix)==f.prefix and pos==f.pos,'actual single live native fact invocation')
                    original=old_fact(actual_core,p,actual_syntax,prefix,pos)
                    r=receipt(token,syntax,original)
                    # No grant. Only diagnostic ablation of the already verified cue.
                    remove=withhold and r['category']=='SOURCE_FACT_EDGE_NATIVE_PREFIX'
                    delivered=rt.no_trace('p91_fact_cue_withheld') if remove else original
                    r.update(withhold_arm=withhold,cue_withheld=remove,delivered_trace_status=delivered.get('trace_status'),delivered_reason=delivered.get('reason'))
                    records.append(r);return delivered
                with hook(q,'fact_context',fact):ctx=old_apical(syntax)
                if not records:
                    r=receipt(token,syntax,ctx)
                    need(r['category'] not in ('SOURCE_FACT_EDGE_NATIVE_PREFIX',),'unobserved fact invocation')
                    r.update(withhold_arm=withhold,cue_withheld=False,delivered_trace_status=ctx.get('trace_status')if ctx else 'disabled',delivered_reason=ctx.get('reason')if ctx else None)
                    records.append(r)
                need(len(records)==1 and token._check(core)is f and token.issued is (ctx if ctx is not None else False),'actual exact delivered pre-cue context')
                token.emit(records[0]);return ctx
            with hook(core,'_language_apical_context',apical):yield
    try:
        rt.NativeTokenScope.scope=scope
        yield
    finally:rt.NativeTokenScope.scope=_ORIGINAL
