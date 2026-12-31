"""M357 bounded typed HDC source journal, exact current owner replay.
No pickle/runtime state. A sealed archive is a durable source transaction
history, not an external source-authentication proof. Journal must be the
sole publication owner; unsealed in-memory mutations are not durable.
"""
from hashlib import sha256
from pathlib import Path
from threading import RLock
import json,os,tempfile,zlib
from .typed_semantic_microzone import RelationSource,RelationAtlas
from .typed_relation_composition import TypedRelationComposition
_MAGIC=b'ORANGE-TYPED-JOURNAL-1\0'
_MAX=64*1024*1024
def canonical(x):return json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()
def _record(s):return [s.subject,s.raw_pin,[list(e) for e in s.edges]]
def _parse(x):
    if type(x)is not list or len(x)!=3 or type(x[2])is not list or any(type(e)is not list or len(e)!=2 for e in x[2]):raise ValueError('canonical source record')
    s=RelationSource.observe(x[0],x[1],[tuple(e) for e in x[2]])
    if _record(s)!=x:raise ValueError('noncanonical source record')
    return s
class TypedSourceJournal:
    def __init__(self,atlas,sources,*,widths=(256,512,1024),split_fallback=True,prepared_prefix=True,shard_fallback=True):
        if type(atlas)is not RelationAtlas:raise ValueError('current fixed atlas')
        initial=tuple(sorted(sources,key=lambda s:s.subject))
        self._lock=RLock();self._initial=initial;self._ops=[];self._config=dict(widths=widths,split_fallback=split_fallback,prepared_prefix=prepared_prefix,shard_fallback=shard_fallback)
        self.owner=TypedRelationComposition(atlas,initial,**self._config);self._initial_pin=self.owner.pin();self._last=self._initial_pin
    def _current(self,p):
        if p!=self._last or self.owner.pin()!=p:raise ValueError('journal sole current publisher required')
    def admit(self,source,*,expected_pin):
        with self._lock,self.owner._lock:
            self._current(expected_pin);op=dict(action='admit',pre=expected_pin,record=_record(source));q=self.owner.admit_source(source,expected_pin=expected_pin);op['post']=q;self._ops.append(op);self._last=q;return q
    def replace(self,source,*,expected_pin,expected_source):
        with self._lock,self.owner._lock:
            self._current(expected_pin);op=dict(action='replace',pre=expected_pin,record=_record(source),expected_source=expected_source);q=self.owner.replace_source(source,expected_pin=expected_pin,expected_source=expected_source);op['post']=q;self._ops.append(op);self._last=q;return q
    def revoke(self,subject,role,target,*,expected_pin,expected_source):
        with self._lock,self.owner._lock:
            self._current(expected_pin);op=dict(action='revoke',pre=expected_pin,subject=subject,role=role,target=target,expected_source=expected_source);q=self.owner.revoke(subject,role,target,expected_pin=expected_pin,expected_source=expected_source);op['post']=q;self._ops.append(op);self._last=q;return q
    def _document(self):return dict(version=1,atlas=self.owner.atlas.pin,config=self._config,initial_pin=self._initial_pin,initial=[_record(s) for s in self._initial],ops=self._ops,final_pin=self._last)
    def seal(self,*,expected_pin):
        with self._lock,self.owner._lock:
            self._current(expected_pin);raw=canonical(self._document())
            if len(raw)>_MAX:raise ValueError('journal bound exceeded')
            return _MAGIC+len(raw).to_bytes(8,'big')+sha256(raw).digest()+zlib.compress(raw,6)
    def write_new(self,path,*,expected_pin):
        blob=self.seal(expected_pin=expected_pin);p=Path(path);fd,tmp=tempfile.mkstemp(prefix='.'+p.name+'.',dir=p.parent)
        try:
            with os.fdopen(fd,'wb') as f:f.write(blob);f.flush();os.fsync(f.fileno())
            os.link(tmp,p) # atomic no overwrite in same directory
            dfd=os.open(p.parent,os.O_RDONLY)
            try:os.fsync(dfd)
            finally:os.close(dfd)
        finally:os.unlink(tmp)
        return sha256(blob).hexdigest()
    @classmethod
    def restore(cls,atlas,blob,*,expected_pin,expected_archive=None):
        if type(atlas)is not RelationAtlas or type(blob)is not bytes or len(blob)>_MAX or not blob.startswith(_MAGIC):raise ValueError('bounded journal archive')
        if expected_archive is not None and sha256(blob).hexdigest()!=expected_archive:raise ValueError('archive identity mismatch')
        i=len(_MAGIC);n=int.from_bytes(blob[i:i+8],'big');digest=blob[i+8:i+40]
        if not 0<n<=_MAX:raise ValueError('bounded decompression')
        z=zlib.decompressobj()
        try:raw=z.decompress(blob[i+40:],n+1)
        except zlib.error as e:raise ValueError('corrupt journal compression') from e
        if len(raw)!=n or not z.eof or z.unused_data or z.unconsumed_tail or sha256(raw).digest()!=digest:raise ValueError('journal payload digest mismatch')
        try:doc=json.loads(raw)
        except (UnicodeDecodeError,json.JSONDecodeError) as e:raise ValueError('invalid journal JSON') from e
        if type(doc)is not dict or set(doc)!=set(('version','atlas','config','initial_pin','initial','ops','final_pin')) or canonical(doc)!=raw or type(doc['version'])is not int or doc['version']!=1 or doc['atlas']!=atlas.pin or doc['final_pin']!=expected_pin:raise ValueError('current canonical journal required')
        cfg=doc['config']
        if type(cfg)is not dict or set(cfg)!=set(('widths','split_fallback','prepared_prefix','shard_fallback')) or type(cfg['widths'])is not list or type(doc['initial'])is not list or type(doc['ops'])is not list or len(doc['initial'])>len(atlas.ids) or len(doc['ops'])>100000:raise ValueError('journal bounded config')
        cfg=dict(cfg);cfg['widths']=tuple(cfg['widths']);initial=tuple(_parse(x) for x in doc['initial'])
        if tuple(sorted(initial,key=lambda s:s.subject))!=initial:raise ValueError('canonical initial ordering')
        j=cls(atlas,initial,**cfg)
        if j.owner.pin()!=doc['initial_pin']:raise ValueError('initial source identity mismatch')
        for op in doc['ops']:
            if type(op)is not dict or op.get('pre')!=j.owner.pin():raise ValueError('broken source transaction chain')
            action=op.get('action')
            if action=='admit' and set(op)=={'action','pre','post','record'}:q=j.admit(_parse(op['record']),expected_pin=op['pre'])
            elif action=='replace' and set(op)=={'action','pre','post','record','expected_source'}:q=j.replace(_parse(op['record']),expected_pin=op['pre'],expected_source=op['expected_source'])
            elif action=='revoke' and set(op)=={'action','pre','post','subject','role','target','expected_source'}:q=j.revoke(op['subject'],op['role'],op['target'],expected_pin=op['pre'],expected_source=op['expected_source'])
            else:raise ValueError('unsupported source transaction')
            if q!=op['post']:raise ValueError('transaction identity mismatch')
        if j.owner.pin()!=expected_pin or canonical(j._document())!=raw:raise ValueError('exact final archive mismatch')
        return j
