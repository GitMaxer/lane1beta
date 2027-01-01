"""Experimental, read-only HKB sidecar with exact existing evidence authority.

The separate hypervector and ZAP are not stuffed into legacy Query.cue64.
Operator resonance is a hypothesis, never an Atlas fact or a write request.
The caller is responsible for authentic physical origin of h and for actual
operator training. Read-dependency pins establish freshness, not causality.
"""
from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
import numpy as np
from ..hkb.body import KnowledgeBody,Interaction,Frame
from ..hkb.contract import Query,decode
from .engine import KnowledgeFrame
from .prepared import PreparedResonator,PreparedRead

@dataclass(frozen=True)
class Dependency:
    packet:bytes
    evidence:Frame

def _location(packet):
    q=Query.parse(packet)
    if len(q.orientations)!=1 or q.uncertain:raise ValueError('single qualified orientation needed')
    return q.scope,q.context,q.time,q.orientations[0].predicate

class BoundOperatorReader:
    """Pin explicit, current, observed dependencies of an operator bank.

    Not a training or provenance oracle. Fit and CAL packets must use
    distinct query/source/group identities; no external results accepted.
    """
    def __init__(self,body,reader,fit_packets,cal_packets,*,cache_dependencies=False,journal_locality=False):
        if not isinstance(body,KnowledgeBody) or not isinstance(reader,PreparedResonator):
            raise ValueError('existing HKB and prepared reader required')
        fit_packets=tuple(fit_packets);cal_packets=tuple(cal_packets)
        if not fit_packets or not cal_packets:raise ValueError('FIT/CAL observed dependencies required')
        locs={_location(p) for p in fit_packets+cal_packets}
        if len(locs)!=1:raise ValueError('one explicit source location per operator bank')
        def pin(packets):
            deps=[]
            for packet in packets:
                q=Query.parse(packet).wire();e=body.read(q)
                if e.status!='observed' or not body.current(q,e):raise ValueError('dependency not currently observed')
                deps.append(Dependency(q,e))
            return tuple(deps)
        fit,cal=pin(fit_packets),pin(cal_packets)
        def unique(deps):
            qs={d.evidence.query_sha for d in deps}
            src={p[0] for d in deps for p in d.evidence.pins}
            groups={p[2] for d in deps for p in d.evidence.pins}
            if len(qs)!=len(deps):raise ValueError('duplicate dependency query')
            return qs,src,groups
        fs,cs=unique(fit),unique(cal)
        if any(a&b for a,b in zip(fs,cs)):raise ValueError('FIT/CAL source overlap')
        self._body=body;self._reader=reader;self._deps=fit+cal;self._location=next(iter(locs))
        self._binding=object()
        if type(cache_dependencies)!=bool or type(journal_locality)!=bool or (journal_locality and not cache_dependencies):raise ValueError('journal locality requires opt-in cache')
        # Match existing HKB trajectory owner/Atlas epoch contract. This
        # optimization is experimental and opt-in for the exact inspected
        # single-writer implementation. No cache across owner replacement.
        self._cache_dependencies=cache_dependencies;self._journal_locality=journal_locality
        self._atlas=body._atlas;self._owner=body._owner;self._journal=body._journal
        self._epoch=None;self._journal_pos=None;self._dependency_result=None;self.dependency_reads=0;self.journal_entries_checked=0
        self._dep_keys=set();self._dep_events=set();self._dep_sources=set()
        for d in self._deps:
            q=Query.parse(d.packet);o=q.orientations[0]
            self._dep_keys.add((q.scope,q.context,q.time,o.predicate,o.from_role,o.identity))
            self._dep_events.update((q.scope,e)for e in d.evidence.events)
            self._dep_sources.update(p[0]for p in d.evidence.pins)
    def _irrelevant_journal_delta(self,epoch):
        if not (self._journal_locality and self._dependency_result is True and self._journal_pos is not None
                and self._body._journal is self._journal and len(self._journal)-self._journal_pos==epoch-self._epoch):
            return False
        for kind,payload in self._journal[self._journal_pos:]:
            self.journal_entries_checked+=1
            if kind=='revoke':
                if not isinstance(payload,tuple) or len(payload)!=5 or payload[0]in self._dep_sources:return False
            elif kind=='write':
                try:
                    row=decode(payload)
                    location=(row['scope'],row['context'],row['time'],row['predicate'])
                    keys={location+(role,identity)for role,identity in zip(self._body.roles[row['predicate']],(row['left'],row['right']),strict=True)}
                    if row['source']in self._dep_sources or (row['scope'],row['event'])in self._dep_events or keys&self._dep_keys:return False
                except (KeyError,ValueError,TypeError):return False
            else:return False
        return True
    def dependencies_current(self):
        if self._body._atlas is not self._atlas or self._body._owner is not self._owner:return False
        epoch=self._atlas.epoch
        if type(epoch)!=int or epoch<0 or (self._epoch is not None and epoch<self._epoch):return False
        if self._cache_dependencies and self._epoch==epoch:return self._dependency_result
        if self._irrelevant_journal_delta(epoch):
            self._epoch=epoch;self._journal_pos=len(self._journal)
            return True
        good=True
        for d in self._deps:
            self.dependency_reads+=1
            if not self._body.current(d.packet,d.evidence):
                good=False;break
        if self._atlas.epoch!=epoch:return False
        if self._cache_dependencies:self._epoch=epoch;self._dependency_result=good;self._journal_pos=len(self._journal)
        return good
    def read(self,packet,frame,g):
        q=Query.parse(packet).wire()
        interaction=self._body.interact(q)
        # Fact and inference stay byte-for-byte unchanged, including v1 cue.
        gate=np.asarray(g,dtype='<f8')
        if not isinstance(frame,KnowledgeFrame) or gate.ndim!=1 or not np.isfinite(gate).all() or np.any(gate<0) or not np.isclose(gate.sum(),1,atol=1e-12):
            raise ValueError('valid independent frame and gate required')
        gate_digest=sha256(gate.tobytes()).hexdigest()
        status='hypothesis';res=None
        if interaction.evidence.status not in ('observed','unknown'):
            status='evidence_refused:'+interaction.evidence.status
        elif _location(q)!=self._location:
            status='location_refused'
        elif not self.dependencies_current():
            status='stale_dependencies'
        else:
            epoch=self._atlas.epoch
            res=self._reader.read(frame,gate)
            if self._atlas.epoch!=epoch:status='changed_during_read';res=None
        return OperatorInteraction(interaction,frame.identity,gate_digest,status,res,self._binding)
    def current(self,value,frame,g):
        """Recompute the complete hypothesis with the same independent inputs.

        A match is freshness/integrity of this detached computation, not
        authorization or verification of physical provenance.
        """
        if not isinstance(value,OperatorInteraction) or value._binding is not self._binding:
            return False
        if not (value.operator_status=='hypothesis' and self.dependencies_current() and self._body.interaction_current(value.hkb)):
            return False
        try: q=self.read(value.hkb.query,frame,g)
        except (ValueError,TypeError,FloatingPointError):return False
        x,y=value.resonance,q.resonance
        return (q.operator_status=='hypothesis' and value.frame_identity==q.frame_identity and
                value.gate_digest==q.gate_digest and x is not None and y is not None and
                x.frame_identity==y.frame_identity and x.selected==y.selected and
                x.costs==y.costs and x.evaluated_nodes==y.evaluated_nodes and
                x.node_digests==y.node_digests and np.array_equal(x.values,y.values))

@dataclass(frozen=True)
class OperatorInteraction:
    hkb:Interaction
    frame_identity:str
    gate_digest:str
    operator_status:str
    resonance:PreparedRead|None
    _binding:object
    @property
    def execution_permitted(self):return False
