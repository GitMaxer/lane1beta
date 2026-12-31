"""M377 durable exact independent-group signed observation journal.
Retain original observation/group/raw references and source transactions,
not merely accepted aggregate typed memory. Trusted archive identity and
current evidence pin required. No authentication of external observers,
no raw sensor payload or native state. Unsealed changes not durable.
"""
from hashlib import sha256
from threading import RLock
import json,zlib
from .independent_evidence_owner import IndependentEvidenceOwner,EvidencePacket
from .typed_semantic_microzone import RelationAtlas
from .typed_source_journal import canonical
_VERSION='orange.independent-evidence-journal.v1'
_MAX=64*1024*1024
def _record(p):return [p.source,p.group,p.subject,p.raw_pin,[list(v)for v in p.claims]]
def _parse(x):
    if type(x)is not list or len(x)!=5 or type(x[4])is not list or any(type(v)is not list or len(v)!=3 for v in x[4]):raise ValueError('canonical observation packet')
    p=EvidencePacket.observe(*x[:4],[tuple(v)for v in x[4]])
    if _record(p)!=x:raise ValueError('noncanonical observation packet')
    return p
class IndependentEvidenceJournal:
    def __init__(self,atlas,packets=(),*,min_groups=2):
        if type(atlas)is not RelationAtlas:raise ValueError('fixed source atlas')
        self._lock=RLock();self._initial=tuple(sorted(packets,key=lambda p:p.source));self._ops=[];self.owner=IndependentEvidenceOwner(atlas,self._initial,min_groups=min_groups);self._initial_pin=self.owner.pin();self._last=self._initial_pin
    def _current(self,p):
        if p!=self._last or not self.owner._current(p):raise ValueError('journal sole current evidence publisher')
    def add(self,packet,*,expected_pin):
        with self._lock,self.owner._lock,self.owner.typed._lock:
            self._current(expected_pin);op=dict(action='add',pre=expected_pin,packet=_record(packet));q=self.owner.add(packet,expected_pin=expected_pin);op['post']=q;self._ops.append(op);self._last=q;return q
    def withdraw(self,source,*,expected_pin,expected_source):
        with self._lock,self.owner._lock,self.owner.typed._lock:
            self._current(expected_pin);op=dict(action='withdraw',pre=expected_pin,source=source,expected_source=expected_source);q=self.owner.withdraw(source,expected_pin=expected_pin,expected_source=expected_source);op['post']=q;self._ops.append(op);self._last=q;return q
    def _document(self):
        return dict(version=_VERSION,atlas=self.owner.atlas.pin,min_groups=self.owner.min_groups,initial_pin=self._initial_pin,initial=[_record(p)for p in self._initial],ops=self._ops,final=self._last,typed_final=self.owner.typed.pin())
    def seal(self,*,expected_pin):
        with self._lock,self.owner._lock,self.owner.typed._lock:
            self._current(expected_pin);raw=canonical(self._document())
            if len(raw)>_MAX:raise ValueError('bounded evidence archive')
            blob=zlib.compress(raw,6);return blob,sha256(blob).hexdigest()
    @classmethod
    def restore(cls,atlas,blob,*,expected_archive,expected_pin):
        if type(atlas)is not RelationAtlas or type(blob)is not bytes or len(blob)>_MAX or type(expected_archive)is not str or sha256(blob).hexdigest()!=expected_archive:raise ValueError('trusted evidence archive identity')
        try:
            z=zlib.decompressobj();raw=z.decompress(blob,_MAX+1)
            if len(raw)>_MAX or not z.eof or z.unused_data or z.unconsumed_tail:raise ValueError('bounded evidence payload')
            d=json.loads(raw)
        except (zlib.error,UnicodeError,json.JSONDecodeError) as e:raise ValueError('invalid evidence archive') from e
        if type(d)is not dict or set(d)!=set(('version','atlas','min_groups','initial_pin','initial','ops','final','typed_final')) or canonical(d)!=raw or d['version']!=_VERSION or d['atlas']!=atlas.pin or d['final']!=expected_pin or type(d['initial'])is not list or type(d['ops'])is not list or len(d['ops'])>100000:raise ValueError('current canonical evidence history')
        initial=tuple(_parse(x)for x in d['initial'])
        if tuple(sorted(initial,key=lambda p:p.source))!=initial:raise ValueError('canonical initial ordering')
        j=cls(atlas,initial,min_groups=d['min_groups'])
        if j.owner.pin()!=d['initial_pin']:raise ValueError('initial evidence identity differs')
        for op in d['ops']:
            if type(op)is not dict or op.get('pre')!=j.owner.pin():raise ValueError('broken evidence history')
            if op.get('action')=='add' and set(op)=={'action','pre','post','packet'}:q=j.add(_parse(op['packet']),expected_pin=op['pre'])
            elif op.get('action')=='withdraw' and set(op)=={'action','pre','post','source','expected_source'}:q=j.withdraw(op['source'],expected_pin=op['pre'],expected_source=op['expected_source'])
            else:raise ValueError('unsupported evidence transaction')
            if q!=op['post']:raise ValueError('evidence transaction identity differs')
        if j.owner.pin()!=expected_pin or j.owner.typed.pin()!=d['typed_final'] or canonical(j._document())!=raw:raise ValueError('exact evidence history differs')
        return j
