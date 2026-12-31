"""M390: content-identity admission guard for existing M377 evidence journal.

raw_pin MUST be externally qualified, name/group-independent content identity.
Exact aliases cannot create an extra group or revive a withdrawn observation.
Same-content repeated source names (even in same group) are refused, not
coalesced or counted. No source authentication or near-duplicate inference.
The strict gate has exactly one underlying M377 typed owner; no second fact
authority. Its pin additionally binds the cumulative content history.
Legacy journals remain unchanged; strict restore explicitly checks history.
"""
from hashlib import sha256
from threading import RLock
from .independent_evidence_owner import EvidencePacket
from .independent_evidence_journal import IndependentEvidenceJournal,_parse

def _start(atlas_pin,initial):
    seen=set()
    for p in initial:
        if type(p)is not EvidencePacket or p.raw_pin in seen:raise ValueError('distinct qualified observation content required')
        seen.add(p.raw_pin)
    return seen,sha256(repr(('strict-evidence-content-v1',atlas_pin,tuple((p.source,p.raw_pin,p.digest())for p in initial))).encode()).hexdigest()

def _step(lineage,action,packet):
    return sha256(repr((lineage,action,packet.source,packet.raw_pin,packet.digest())).encode()).hexdigest()

class StrictEvidenceHistory:
    def __init__(self,atlas,packets=(),*,min_groups=2):
        initial=tuple(sorted(packets,key=lambda p:p.source))
        seen,lineage=_start(atlas.pin,initial)
        self._init(IndependentEvidenceJournal(atlas,initial,min_groups=min_groups),seen,lineage)
    def _init(self,j,seen,lineage):
        self._lock=RLock();self._journal=j;self._seen=seen;self._lineage=lineage;self._last=j.owner.pin();self._pin=self._mix(self._last,lineage)
    @staticmethod
    def _mix(inner,lineage):
        return sha256(repr(('strict-evidence-history-v1',inner,lineage)).encode()).hexdigest()
    def pin(self):
        with self._lock:return self._pin
    def _check(self,pin):
        if pin!=self._pin or self._journal._last!=self._last or not self._journal.owner._current(self._last):raise ValueError('current strict content history required')
    def _publish(self,inner,lineage):
        self._last=inner;self._lineage=lineage;self._pin=self._mix(inner,lineage);return self._pin
    def add(self,packet,*,expected_pin):
        j=self._journal
        with self._lock,j._lock,j.owner._lock,j.owner.typed._lock:
            self._check(expected_pin)
            if type(packet)is not EvidencePacket or packet.raw_pin in self._seen:raise ValueError('reused or retired raw content')
            p=_step(self._lineage,'add',packet);q=j.add(packet,expected_pin=self._last)
            self._seen.add(packet.raw_pin);return self._publish(q,p)
    def withdraw(self,source,*,expected_pin,expected_source):
        j=self._journal
        with self._lock,j._lock,j.owner._lock,j.owner.typed._lock:
            self._check(expected_pin);packet=j.owner._packets.get(source)
            if packet is None or packet.digest()!=expected_source:raise ValueError('current observed content required')
            p=_step(self._lineage,'withdraw',packet);q=j.withdraw(source,expected_pin=self._last,expected_source=expected_source)
            return self._publish(q,p)
    def query(self,subject,role,target,*,expected_pin):
        j=self._journal
        with self._lock,j._lock,j.owner._lock,j.owner.typed._lock:
            self._check(expected_pin);return j.owner.query(subject,role,target,expected_pin=self._last)
    def verify(self,receipt,*,expected_pin):
        j=self._journal
        with self._lock,j._lock,j.owner._lock,j.owner.typed._lock:
            try:self._check(expected_pin)
            except ValueError:return False
            return j.owner.verify(receipt,expected_pin=self._last)
    def seal(self,*,expected_pin):
        """Existing canonical archive, trusted outer strict and inner pins.
        Caller persists strict pin, inner pin, archive SHA together.
        """
        j=self._journal
        with self._lock,j._lock,j.owner._lock,j.owner.typed._lock:
            self._check(expected_pin);blob,sha=j.seal(expected_pin=self._last)
            return blob,sha,self._last
    @classmethod
    def restore(cls,atlas,blob,*,expected_archive,expected_pin,expected_inner):
        j=IndependentEvidenceJournal.restore(atlas,blob,expected_archive=expected_archive,expected_pin=expected_inner)
        seen,lineage=_start(atlas.pin,j._initial);active={p.source:p for p in j._initial}
        for op in j._ops:
            if op['action']=='add':
                p=_parse(op['packet'])
                if p.raw_pin in seen:raise ValueError('historical raw content reuse')
                if p.source in active:raise ValueError('historical source reuse')
                seen.add(p.raw_pin);active[p.source]=p
            else:
                p=active.pop(op['source'])
            lineage=_step(lineage,op['action'],p)
        if cls._mix(expected_inner,lineage)!=expected_pin:raise ValueError('trusted strict lineage differs')
        result=cls.__new__(cls);result._init(j,seen,lineage);return result
