"""Authenticated same-CAS transient closure for actual training/source tape.
Detached extension only; no modification of existing source or native runtime.
A source commit cannot be undone by failed optional derived certification.
"""
from dataclasses import replace
from ..hkb.contract import Observation,require
from ..hkb.body import _id
from ..purple_hkb_fast_tape_jan01.gate import TapeGate,Write,Revoke
from ..purple_hkb_fast_tape_jan01.tape import closure,FEATURES
from ..purple_hkb_packed_domains_jan01.domains import D,slot
from ..purple_hkb_mixed_transfer_jan01.gate import Gate,State,row_at,table_of,ZERO
from ..purple_hkb_mixed_transfer_jan01.library import Library

class AuditGuard:
    def __init__(self,gate):self.gate=gate;self.base=gate.guard;self.tape=gate.tape
    def current(self):
        g=self.gate
        return not g.retired and g.guard is self.base and g.tape is self.tape and self.base.current()

def row_for(state,sid,owner):
    e=state.sources.get(sid);return Observation.parse(e.record.raw,owner.parameters)if e is not None else None

def impact(tape,rows):
    """Old actual co-posting/chain closure, before any source writes."""
    o=tape.owner;state=tape.state;events=set();keys=set()
    for r in rows:
        if r is not None:events.add(_id(r.scope,r.event));keys.update(o._keys(r))
    for e in tuple(events):
        for witness in state.index.get(('event',e),()):
            r=row_for(state,witness.pin.source_id,o)
            require(r is not None and _id(r.scope,r.event)==e,'exact old source variant')
            keys.update(o._keys(r))
    for k in keys:events.update(o._postings.get(k,{}))
    targets=closure(tape._events,tape._needs,events)
    ff=set();domains=set()
    for k in targets:
        c=tape._chains.get(k)
        if c is None:continue
        for i,a in enumerate(c.alphas):
            if a is not None:
                ff.add(FEATURES[i])
                if i==0:domains.add(slot(c.cell))
    return ff,domains

def preflight(g,ops):
    """Candidate input records in order, actual old source state only.
    No source contribution or mutation is attributed until journal replay.
    """
    t=g.tape;o=g.owner;overlay={};out=[]
    for op in ops:
        if type(op)is Write:
            row=Observation.parse(op.packet,o.parameters);sid=row.source
            old=overlay[sid]if sid in overlay else row_for(t.state,sid,o)
            overlay[sid]=row;out.append(('write',row,sid,impact(t,(old,row))))
        elif type(op)is Revoke:
            sid=op.receipt[0];old=overlay[sid]if sid in overlay else row_for(t.state,sid,o)
            require(old is not None,'missing prior source revocation')
            overlay[sid]=None;out.append(('revoke',op.receipt,sid,impact(t,(old,))))
        else:raise ValueError('typed source operations')
    return out

class AuditedTapeGate(TapeGate):
    def __init__(self,owner):
        self.retired=False;super().__init__(owner);self.tape.guard=AuditGuard(self);self.last_aba_domains=();self.last_aba_features=()
    def commit(self,plan):
        require(not self.retired and self.plan is plan,'current audited source plan')
        try:before=len(self.owner._journal);versions=self.tape.versions;proposed=preflight(self,plan.ops)
        except Exception:
            if self.plan is plan:self.cancel(plan)
            raise
        # Parent checks complete source CAS, journal writes, exact prior keys,
        # tape consistency, rollback. Do not mask parent rollback exceptions.
        result=super().commit(plan)
        try:
            actual=self.owner._journal[before:];require(len(actual)==result['writes'],'complete actual journal suffix')
            cursor=0;written=set();revoked=set();features=set();domains=set()
            for kind,raw in actual:
                value=Observation.parse(raw,self.owner.parameters)if kind=='write'else tuple(raw)
                while cursor<len(proposed)and (proposed[cursor][0]!=kind or proposed[cursor][1]!=value):cursor+=1
                require(cursor<len(proposed),'unmatched actual committed journal operation')
                _,_,sid,(ff,dd)=proposed[cursor];cursor+=1
                (written if kind=='write'else revoked).add(sid);features.update(ff);domains.update(dd)
            # Same-CAS ephemeral write+revoke can hide arbitrarily many
            # competing old events behind unchanged final Merkle roots.
            transient=bool(written&revoked)
            after=list(self.tape.versions);forced=[]
            if transient:
                for i,f in enumerate(FEATURES):
                    if f in features and after[i]==versions[i]:after[i]+=1;forced.append(f)
            self.tape.versions=tuple(after);self.last_aba_features=tuple(forced);self.last_aba_domains=tuple(sorted(domains))if transient else ()
            require(self.tape.current(),'committed tape not current')
            return result|dict(derived_status='current',forced_aba_features=self.last_aba_features,transient_domains=self.last_aba_domains)
        except (ValueError,TypeError,AttributeError,KeyError,IndexError)as exc:
            self.retired=True;self.last_aba_domains=tuple(range(D));self.last_aba_features=tuple(FEATURES)
            return result|dict(derived_status='retired_explicit_rebuild',reason=str(exc),forced_aba_features=self.last_aba_features,transient_domains=self.last_aba_domains)

def audited(t):
    g=t.guard
    return type(g)is AuditGuard and g.tape is t and type(g.gate)is AuditedTapeGate and g.gate.tape is t

class AuditedMixedGate(Gate):
    __slots__=()
    def __init__(self,actual,independent,library):
        require(type(actual)is AuditedTapeGate and type(independent)is AuditedTapeGate and type(library)is Library and all(audited(t)for t in library.tapes),'exact audited source and target tapes')
        super().__init__(actual,independent,library)
    def current(self):
        # A copied/resealed state observed as unissued is retired, not able
        # to regain authority by restoring an earlier object reference.
        if self.state is not self._issued:
            self._issued=None
            return False
        return super().current()
    def invalidate_sources(self):
        require(self.current(),'retired or stale mixed gate')
        return super().invalidate_sources()
    def replace_prior(self,i,new):
        require(self.current(),'retired or stale mixed gate')
        return super().replace_prior(i,new)
    def transact(self,which,ops):
        require(self.current()and which in ('target','guard'),'current audited target or guard')
        actual=self.actual if which=='target'else self.independent;epoch=actual.owner._atlas.epoch
        try:affected,result=super().transact(which,ops)
        except (ValueError,TypeError,AttributeError,KeyError,IndexError)as exc:
            # Distinguish derived-gate postcommit failure from a reverted
            # actual transaction. No stale admission after source advance.
            if actual.owner._atlas.epoch==epoch:raise
            self._issued=None
            return list(range(D)),dict(derived_status='retired_explicit_rebuild',source_committed=True,reason=str(exc))
        if result.get('derived_status')!='current':
            self._issued=None;return list(range(D)),result
        old=self.state;extra=set(actual.last_aba_domains)-set(affected)
        if extra:
            rows=[];handles=[]
            for i,h in enumerate(old.handles):
                r=row_at(old.table,i)
                if i in extra:
                    rows.append((0,r[1],r[2]+1,0,0,0,0.,0.,r[8],r[9],ZERO,ZERO));handles.append(None)
                else:rows.append(r);handles.append(h)
            self._publish(replace(old,table=table_of(rows),handles=tuple(handles)))
            for i,h in enumerate(old.handles):
                if i not in extra and h is not None:require(self.state.handles[i] is h and h.current(),'unaffected source domain changed')
        require(self.current(),'audited mixed source changed')
        return sorted(set(affected)|extra),result
