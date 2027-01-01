"""Explicit actual-source enrollment for independent Theta access laws.

M may acquire actual observations outside an enrolled fit/cal set without
silently enrolling them into an access operator. Existing global TapeLaw is
unchanged. This detached alternative independently audits exact selected
chain source/provenance and authenticated sequential source transitions.
A selected relevant ABA retires the old handle even if final stamps equal.
"""
from dataclasses import dataclass
from types import SimpleNamespace
from hashlib import sha256
import numpy as np
from ..hkb.contract import encode,require,Observation
from ..hkb.body import _id
from ..purple_hkb_deep_law_jan01.histories import FEATURES
from ..purple_hkb_deep_law_jan01.models import Spec,BYTE_CAP,CAL_MAE,CAL_MAX,spec_bytes,select
from ..purple_hkb_fast_tape_jan01.law import TapeLaw
from ..purple_hkb_fast_tape_jan01.tape import leaves,stamp_event,chain_for,apply,flat,sem,prov,count
from ..purple_hkb_same_owner_tape_jan01.observer import Observer,derive
from ..purple_hkb_persistent_sole_jan01.gate import PersistentCompactGate
from ..purple_hkb_persistent_sole_jan01.transition import Transition
from ..purple_hkb_compact_issuance_jan01.accounting import heap

MAX_MEMBERS=1024
META_CAP=512<<10
PACK_BUILD_WORKSPACE=4<<20
def H(x):return sha256(encode(x)).hexdigest()

@dataclass(frozen=True,slots=True)
class Pin:
    owner:object
    atlas:object
    state_id:int
    root:bytes
    epoch:int
    journal_len:int
def pin(observer):
    require(type(observer)is Observer and type(observer.body)is PersistentCompactGate and observer.owner is observer.body.owner and observer.body.guard.current(),'explicit current same source observer')
    o=observer.owner;a=o._atlas;s=a._state
    return Pin(o._owner,a,id(s),s.seal,s.epoch,len(o._journal))

@dataclass(frozen=True,slots=True)
class Selected:
    feature:int
    members:tuple
    events:frozenset
    temporal_needs:frozenset
    groups:frozenset
    entities:frozenset
    cells:frozenset
    support:tuple
    fit_count:int
    cal_count:int
    semantic:str
    provenance:str
    tree_semantic:bytes
    tree_provenance:bytes

def actual_reconstruct(observer,members):
    # Independent complete candidate roster from authoritative current
    # Atlas entries, not the derived Tape maps. Then qualify actual paired
    # source receipts and reconstruct each temporal chain from its actual
    # unique predecessor keys. No source fact copied as model output.
    o=observer.owner;before=pin(observer);potential={};stamps={};events={};prefixes={}
    for sid,entry in o._atlas._state.sources.items():
        row=Observation.parse(entry.record.raw,o.parameters)
        if row.predicate.startswith('prep-'):
            k=(row.scope,row.context,row.time,row.right,row.partition)
            potential.setdefault(k,set()).add(_id(row.scope,row.event))
    def actual(eid):
        if eid not in stamps:stamps[eid]=stamp_event(o,eid)
        z=stamps[eid]
        if z is not None:events[eid]=z
        return z
    def before_key(k):
        if k not in prefixes:
            prefixes[k]=set(e for e in sorted(potential.get(k,()))if (z:=actual(e))is not None and z.prefix()==k)
        return prefixes[k]
    result={}
    for eid in members:
        target=actual(eid);require(target is not None and target.target(),'actual enrolled target missing')
        second=before_key(target.need());require(len(second)==1,'actual enrolled second predecessor missing/ambiguous')
        s=actual(next(iter(second)));first=before_key(s.need());require(len(first)==1,'actual enrolled first predecessor missing/ambiguous')
        actual(next(iter(first)))
        c=chain_for(events,prefixes,eid,o.roles);require(c is not None,'actual enrolled chronology/source pair mismatch');result[eid]=c
    require(pin(observer)==before,'source changed during independent selected roster')
    return result

def selected(observer,feature,members,*,independent=False,metadata_cap=META_CAP):
    require(metadata_cap in (META_CAP,PACK_BUILD_WORKSPACE),'explicit transient metadata construction cap')
    require(type(feature)is int and feature in FEATURES and type(members)is tuple and 0<len(members)<=MAX_MEMBERS and all(type(k)is str for k in members) and tuple(sorted(set(members)))==members,'explicit bounded enrollment roster')
    p=pin(observer);t=observer.tape;require(t is not None and t.current(),'actual current tape')
    qualified=actual_reconstruct(observer,members)if independent else None
    fi=FEATURES.index(feature);tree_updates={};events=set();temporal_needs=set();groups=set();entities=set();cells=set();semantic=[];proof=[];sets={'fit':[],'validate':[]}
    for k in members:
        c=t._chains.get(k)
        if qualified is not None:require(c==qualified[k],'actual independent enrolled chain/Tape mismatch');c=qualified[k]
        require(c is not None and c.target==k and c.alphas[fi] is not None and c.part in sets and c.cell not in cells,'missing/ambiguous enrolled actual chain')
        x=float(c.alphas[fi]);require(np.isfinite(x)and 0<=x<=1,'finite actual alpha');cells.add(c.cell);events.update(c.events);groups.update(c.groups)
        for j,e in enumerate(c.events):
            s=t.events[e];entities.update((s.row.left,s.row.right))
            if j:temporal_needs.add(s.need())
        tree_updates[flat(c.cell)]=c;semantic.append((c.cell,c.part,x.hex()));proof.append((k,c.events,c.part,c.cell,c.receipt_proof.hex(),c.groups));sets[c.part].append((c.cell,x))
    out={}
    for part,rows in sets.items():
        rows=sorted(rows);require(rows,'actual fit and separate calibration source')
        out[part]=(np.array([r[0]for r in rows],dtype=int),np.array([r[1]for r in rows],dtype=float))
    fx,fy=out['fit'];cx,cy=out['validate'];sup=tuple(tuple(map(int,np.unique(fx[:,i])))for i in range(fx.shape[1]))
    require(len(fx)>=24 and len(cx)>=12 and t.current()and pin(observer)==p,'bounded current enrollment qualification')
    root,_=apply(None,tree_updates,fi);require(count(root)==len(members),'complete selected tree count')
    q=Selected(feature,members,frozenset(events),frozenset(temporal_needs),frozenset(groups),frozenset(entities),frozenset(cells),sup,len(fx),len(cx),H([feature,sorted(semantic)]),H([feature,sorted(proof)]),sem(root),prov(root))
    require(heap(q)<=metadata_cap,'enrollment metadata construction cap')
    return q,out

def initial_roster(observer,feature):
    # Explicit caller selects these actual current chain identities once.
    # This function is not used to auto-expand a live enrollment.
    t=observer.tape;require(t is not None and t.current()and feature in FEATURES,'actual source feature')
    return tuple(sorted(c.target for c in leaves(t.roots[FEATURES.index(feature)])))

def cal(spec,data):
    fx,fy=data['fit'];cx,cy=data['validate'];v=np.asarray(spec.predict(cx))
    require(np.isfinite(v).all()and np.all(v>=0)and np.all(v<=1),'bounded current calibration')
    e=np.abs(v-cy);a=float(e.mean());m=float(e.max());require(a<=CAL_MAE and m<=CAL_MAX,'independent current enrolled calibration failed')
    return a,m

class Law:
    def __init__(self,observer,feature,members,spec,*,serial=0,expected_semantic=None):
        require(type(spec)is Spec and spec_bytes(spec)<=BYTE_CAP and type(serial)is int and serial>=0,'bounded exact model descriptor')
        q,data=selected(observer,feature,members,independent=True)
        require(expected_semantic is None or q.semantic==expected_semantic,'selected semantic source changed')
        mae,worst=cal(spec,data);self.observer=observer;self.feature=feature;self.members=members;self.spec=spec;self.selection=q;self.cal_mae=mae;self.cal_max=worst;self.serial=serial;self.source=pin(observer);self._retired=False;self.reason=None
        self.digest=H([feature,q.semantic,q.provenance,serial,q.fit_count,q.cal_count,mae,worst,sha256(spec.packed()).hexdigest()])
        self._issue=(observer,observer.tape,spec,q,members,self.digest,serial,mae,worst);self._source_issue=self.source
    @classmethod
    def from_global(cls,observer,law,members):
        require(type(law)is TapeLaw and law.current()and law.tape is observer.tape,'actual global current source law')
        # Initial comparison validates the very same fixed operator on the
        # explicit selected fit/cal source; no labels beyond actual receipts.
        require(members==initial_roster(observer,law.feature),'global operator was fit on the complete initial roster only')
        result=cls(observer,law.feature,members,law.spec);q=result.selection
        require(q.tree_semantic==law.semantic and q.tree_provenance==law.provenance and q.fit_count==law.fit_count and q.cal_count==law.cal_count and tuple(sorted(q.groups))==law.groups,'global training tree differs from independently enrolled source')
        return result
    @property
    def retired(self):return self._retired
    def intact(self):
        a,b,c,d,e,h,s,m,w=self._issue
        return (a is self.observer and b is self.observer.tape and c is self.spec and d is self.selection and e is self.members and (h,s,m,w)==(self.digest,self.serial,self.cal_mae,self.cal_max) and self.source is self._source_issue and self.feature==self.selection.feature)
    def source_current(self):
        try:
            if self.retired:return False
            if not self.intact():self.retire('forged or replaced admitted state');return False
            return self.observer.tape.current()and pin(self.observer)==self.source
        except (ValueError,TypeError,AttributeError):return False
    def current(self):
        return self.source_current()and self.observer.body._state()[1]is not None
    def retire(self,reason):
        self._retired=True;self.reason=str(reason);return dict(status='retired_explicit_requalification',reason=self.reason,source_replayed=False)
    def advance(self,prior,transition):
        # Caller holds prior immutable source state only over actual CAS.
        old=self.source
        if self.retired:return dict(status='retired_explicit_requalification',reason=self.reason,source_replayed=False)
        try:
            require(self.intact()and type(transition)is Transition and transition.gate is self.observer.body and transition.current()and id(prior)==old.state_id and prior.seal==old.root and prior.epoch==old.epoch and transition.prior_journal_len==old.journal_len,'missed or forged source transition')
            events,transient,_,_=derive(SimpleNamespace(owner=self.observer.owner,state=prior),transition)
            # A different actual prep event/predicate can briefly share a
            # selected predecessor chronology key without sharing its HKB
            # address. Inspect every actual committed write and revoke row,
            # including intermediate values that disappear in final M.
            needs=set();seen={}
            for op,raw in self.observer.owner._journal[old.journal_len:transition.current_journal_len]:
                if op=='write':
                    row=Observation.parse(raw,self.observer.owner.parameters);seen[row.source]=row
                else:
                    require(op=='revoke','actual source action');sid=raw[0];row=seen.get(sid)
                    if row is None:
                        entry=prior.sources.get(sid);require(entry is not None,'missing prior actual revoked row');row=Observation.parse(entry.record.raw,self.observer.owner.parameters)
                    seen[sid]=row
                if row.predicate.startswith('prep-'):needs.add((row.scope,row.context,row.time,row.right,row.partition))
            require(not(set(events)&self.selection.events or needs&self.selection.temporal_needs),'selected source/chronology changed: explicit requalification required')
            q,_=selected(self.observer,self.feature,self.members)
            require(q==self.selection,'enrolled source evidence changed')
            self.source=pin(self.observer);self._source_issue=self.source
            require(self.source_current(),'source changed during selected proof update')
            return dict(status='same_enrolled_law',retained_digest=self.digest,source_replayed=False,unrelated_events=len(set(events)-self.selection.events),selected_events=len(set(events)&self.selection.events))
        except (ValueError,TypeError,AttributeError,KeyError,IndexError)as exc:return self.retire(exc)
    def requalify(self):
        # Same immutable Spec only with exact enrolled semantic statistics;
        # prior handle remains retired and cannot be revived.
        require(self.intact()and self.observer.tape is not None and self.observer.tape.current(),'explicit genuine prior capability')
        q=Law(self.observer,self.feature,self.members,self.spec,serial=self.serial+1,expected_semantic=self.selection.semantic)
        self.retire('explicit new handle');return q
    def refit(self,seed,*,members=None):
        require(self.intact()and self.observer.tape is not None and self.observer.tape.current(),'typed prior enrollment')
        members=self.members if members is None else members
        q,data=selected(self.observer,self.feature,members,independent=True);fx,fy=data['fit'];cx,cy=data['validate']
        spec,report=select(self.spec.family,fx,fy,cx,cy,seed)
        if spec is None or not report['admitted']:return None,report
        law=Law(self.observer,self.feature,members,spec,serial=self.serial+1);self.retire('explicit new operator')
        return law,report
    def audit(self):
        require(self.source_current(),'current selected source capability');q,data=selected(self.observer,self.feature,self.members,independent=True);a,m=cal(self.spec,data)
        require(q==self.selection and a==self.cal_mae and m==self.cal_max,'complete enrolled law audit mismatch')
        return dict(members=len(q.members),selection_heap=heap(q),model_heap=spec_bytes(self.spec),source_replayed=False)
