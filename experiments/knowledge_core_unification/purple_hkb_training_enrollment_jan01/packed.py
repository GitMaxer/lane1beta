"""Lossless bounded explicit-enrollment metadata; no probabilistic filters.
Exact SHA-256 event IDs, variable canonical strings/temporal keys and exact
categorical bitset. Raw source and compact operator remain separate.
"""
from dataclasses import dataclass
from types import SimpleNamespace
import struct
from hashlib import sha256
from ..hkb.contract import encode,require,Observation
from ..purple_hkb_fast_tape_jan01.tape import flat
from ..purple_hkb_deep_law_jan01.models import SHAPE,Spec,spec_bytes,select
from ..purple_hkb_same_owner_tape_jan01.observer import derive
from ..purple_hkb_persistent_sole_jan01.transition import Transition
from ..purple_hkb_compact_issuance_jan01.accounting import heap
from .enrollment import Law,Selected,META_CAP,PACK_BUILD_WORKSPACE,selected,pin,cal,H,initial_roster
from ..purple_hkb_fast_tape_jan01.law import TapeLaw

@dataclass(frozen=True,slots=True)
class HexSet:
    raw:bytes
    @classmethod
    def make(cls,keys):
        xs=sorted(set(keys));require(all(type(x)is str and len(x)==64 and bytes.fromhex(x).hex()==x for x in xs),'canonical source event identities')
        return cls(b''.join(bytes.fromhex(x)for x in xs))
    def __len__(self):return len(self.raw)//32
    def __contains__(self,x):
        if type(x)is not str or len(x)!=64:return False
        try:b=bytes.fromhex(x)
        except ValueError:return False
        if b.hex()!=x:return False
        lo=0;hi=len(self)
        while lo<hi:
            m=(lo+hi)//2;v=self.raw[m*32:(m+1)*32]
            if v<b:lo=m+1
            else:hi=m
        return lo<len(self) and self.raw[lo*32:(lo+1)*32]==b
    def tuple(self):return tuple(self.raw[i:i+32].hex()for i in range(0,len(self.raw),32))
@dataclass(frozen=True,slots=True)
class VarSet:
    codec:str
    raw:bytes
    offsets:bytes
    @staticmethod
    def encode_key(codec,k):
        if codec=='text':
            require(type(k)is str,'typed text key');return k.encode('utf-8')
        require(codec=='json'and type(k)is tuple,'typed temporal key');return encode(k)
    @classmethod
    def make(cls,keys,codec):
        xs=sorted(set(cls.encode_key(codec,x)for x in keys));offsets=[0];parts=[]
        for x in xs:parts.append(x);offsets.append(offsets[-1]+len(x))
        require(offsets[-1]<META_CAP,'bounded packed string data')
        return cls(codec,b''.join(parts),struct.pack('<'+'I'*len(offsets),*offsets))
    def __len__(self):return len(self.offsets)//4-1
    def at(self,i):
        a,b=struct.unpack_from('<II',self.offsets,i*4);return self.raw[a:b]
    def __contains__(self,x):
        try:b=self.encode_key(self.codec,x)
        except (ValueError,TypeError):return False
        lo=0;hi=len(self)
        while lo<hi:
            m=(lo+hi)//2
            if self.at(m)<b:lo=m+1
            else:hi=m
        return lo<len(self) and self.at(lo)==b
@dataclass(frozen=True,slots=True)
class Cells:
    raw:bytes
    @classmethod
    def make(cls,cells):
        n=1
        for s in SHAPE:n*=s
        b=bytearray((n+7)//8)
        for c in cells:
            i=flat(c);b[i//8]|=1<<(i%8)
        return cls(bytes(b))
    def __contains__(self,c):
        if type(c)is not tuple or len(c)!=len(SHAPE)or any(type(x)is not int or not 0<=x<n for x,n in zip(c,SHAPE)):return False
        i=flat(c);return bool(self.raw[i//8] & (1<<(i%8)))
@dataclass(frozen=True,slots=True)
class PackedSelected:
    feature:int
    member_ids:HexSet
    events:HexSet
    temporal_needs:VarSet
    groups:VarSet
    entities:VarSet
    cells:Cells
    support:tuple
    fit_count:int
    cal_count:int
    semantic:str
    provenance:str
    tree_semantic:bytes
    tree_provenance:bytes
    @classmethod
    def make(cls,q):
        require(type(q)is Selected,'actual independently selected source roster')
        value=cls(q.feature,HexSet.make(q.members),HexSet.make(q.events),VarSet.make(q.temporal_needs,'json'),VarSet.make(q.groups,'text'),VarSet.make(q.entities,'text'),Cells.make(q.cells),q.support,q.fit_count,q.cal_count,q.semantic,q.provenance,q.tree_semantic,q.tree_provenance)
        require(value.members==q.members and all(e in value.events for e in q.events)and len(value.events)==len(q.events)and all(n in value.temporal_needs for n in q.temporal_needs)and len(value.temporal_needs)==len(q.temporal_needs)and all(g in value.groups for g in q.groups)and len(value.groups)==len(q.groups)and all(e in value.entities for e in q.entities)and len(value.entities)==len(q.entities)and all(c in value.cells for c in q.cells),'exact lossless selected metadata')
        require(heap(value)<=META_CAP,'bounded packed enrollment')
        return value
    @property
    def members(self):return self.member_ids.tuple()

class PackedLaw:
    @classmethod
    def _build(cls,observer,feature,members,spec,serial=0,expected_semantic=None,global_law=None):
        require(type(spec)is Spec and spec_bytes(spec)<=4096 and type(serial)is int and serial>=0,'bounded exact operator descriptor')
        q,data=selected(observer,feature,members,independent=True,metadata_cap=PACK_BUILD_WORKSPACE)
        require(expected_semantic is None or q.semantic==expected_semantic,'selected semantic source changed')
        if global_law is not None:
            require(type(global_law)is TapeLaw and global_law.current()and global_law.tape is observer.tape and global_law.spec is spec and q.tree_semantic==global_law.semantic and q.tree_provenance==global_law.provenance and q.fit_count==global_law.fit_count and q.cal_count==global_law.cal_count and tuple(sorted(q.groups))==global_law.groups,'actual complete initial global training proof')
        mae,worst=cal(spec,data);packed=PackedSelected.make(q)
        obj=object.__new__(cls);obj.observer=observer;obj.spec=spec;obj.feature=feature;obj.selection=packed;obj.serial=serial;obj.cal_mae=mae;obj.cal_max=worst
        obj.digest=H([feature,q.semantic,q.provenance,serial,q.fit_count,q.cal_count,mae,worst,sha256(spec.packed()).hexdigest()])
        obj.build_metadata_heap=heap((q,packed));require(obj.build_metadata_heap<=PACK_BUILD_WORKSPACE,'transient packed source proof workspace cap')
        obj.source=pin(observer);obj._source_issue=obj.source;obj._retired=False;obj.reason=None
        obj._issue=(observer,observer.tape,spec,packed,feature,serial,mae,worst,obj.digest)
        require(obj.current(),'packed actual source changed during issuance');return obj
    @classmethod
    def from_raw(cls,raw):
        require(type(raw)is Law and raw.current(),'explicit actual raw enrolled law for exact packing')
        raw.audit();q=cls._build(raw.observer,raw.feature,raw.members,raw.spec,raw.serial,raw.selection.semantic)
        require(q.digest==raw.digest,'exact raw/packed selected proof');return q
    @classmethod
    def from_global(cls,observer,law,members):
        require(type(law)is TapeLaw and law.current()and law.tape is observer.tape and members==initial_roster(observer,law.feature),'actual initial complete global roster')
        return cls._build(observer,law.feature,members,law.spec,global_law=law)
    @property
    def members(self):return self.selection.members
    @property
    def retired(self):return self._retired
    def intact(self):
        a,b,c,d,feature,serial,mae,worst,digest=self._issue
        return (a is self.observer and b is self.observer.tape and c is self.spec and d is self.selection and self.source is self._source_issue and (feature,serial,mae,worst,digest)==(self.feature,self.serial,self.cal_mae,self.cal_max,self.digest))
    def retire(self,reason):
        self._retired=True;self.reason=str(reason);return dict(status='retired_explicit_requalification',reason=self.reason,source_replayed=False)
    def source_current(self):
        try:
            if self.retired:return False
            if not self.intact():self.retire('forged or replaced admitted state');return False
            return self.observer.tape.current()and pin(self.observer)==self.source
        except (ValueError,TypeError,AttributeError):return False
    def current(self):return self.source_current()and self.observer.body._state()[1]is not None
    def advance(self,prior,transition):
        old=self.source
        if self.retired:return dict(status='retired_explicit_requalification',reason=self.reason,source_replayed=False)
        try:
            require(self.intact()and type(transition)is Transition and transition.gate is self.observer.body and transition.current()and id(prior)==old.state_id and prior.seal==old.root and prior.epoch==old.epoch and transition.prior_journal_len==old.journal_len,'missed or forged source transition')
            events,transient,_,_=derive(SimpleNamespace(owner=self.observer.owner,state=prior),transition)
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
            require(not(any(e in self.selection.events for e in events)or any(k in self.selection.temporal_needs for k in needs)),'selected source/chronology changed: explicit requalification required')
            q,_=selected(self.observer,self.feature,self.members,metadata_cap=PACK_BUILD_WORKSPACE);candidate=PackedSelected.make(q)
            require(candidate==self.selection,'enrolled source evidence changed')
            peak=heap((q,self.selection,candidate));require(peak<=PACK_BUILD_WORKSPACE,'transient packed update workspace cap')
            self.source=pin(self.observer);self._source_issue=self.source
            require(self.source_current(),'source changed during selected proof update')
            return dict(status='same_enrolled_law',retained_digest=self.digest,source_replayed=False,transient_metadata_heap=peak)
        except (ValueError,TypeError,AttributeError,KeyError,IndexError)as exc:return self.retire(exc)
    def requalify(self):
        require(self.intact()and self.observer.tape is not None and self.observer.tape.current(),'explicit genuine prior capability')
        q=PackedLaw._build(self.observer,self.feature,self.members,self.spec,self.serial+1,self.selection.semantic);self.retire('explicit new handle');return q
    def refit(self,seed,*,members=None):
        require(self.intact()and self.observer.tape is not None and self.observer.tape.current(),'typed prior enrollment')
        members=self.members if members is None else members
        q,data=selected(self.observer,self.feature,members,independent=True,metadata_cap=PACK_BUILD_WORKSPACE);fx,fy=data['fit'];cx,cy=data['validate'];spec,report=select(self.spec.family,fx,fy,cx,cy,seed)
        if spec is None or not report['admitted']:return None,report
        law=PackedLaw._build(self.observer,self.feature,members,spec,self.serial+1);self.retire('explicit new operator');return law,report
    def audit(self):
        require(self.source_current(),'actual current packed enrollment')
        q,data=selected(self.observer,self.feature,self.members,independent=True,metadata_cap=PACK_BUILD_WORKSPACE);a,m=cal(self.spec,data)
        require(PackedSelected.make(q)==self.selection and a==self.cal_mae and m==self.cal_max,'complete actual current packed source proof')
        return dict(members=len(self.selection.member_ids),selection_heap=heap(self.selection),model_heap=spec_bytes(self.spec),transient_build_metadata_heap=self.build_metadata_heap,source_replayed=False)
