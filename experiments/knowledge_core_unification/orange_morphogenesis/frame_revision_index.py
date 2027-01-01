"""M436 source-current batch revision of ordered memory frame archives.
One exact native codebook diff plus inverse frame postings. Unaffected
frames rebind generation/row references without reading their dense source
address bytes again; affected frames remain refused, no semantic repair.
Old archives fully verified during preparation. New owners explicitly pinned.
"""
from dataclasses import dataclass
from hashlib import sha256
import numpy as np
from .ordered_frame_archive import OrderedFrameStore,HEAD,MAGIC
from .harmonic_sparse_postings import _freeze

@dataclass(frozen=True)
class RevisionResult:
    old_owner:str
    new_owner:str
    new_source:str
    changed_rows:int
    affected:tuple[int,...]
    rebound:tuple[bytes|None,...]
    execution_permitted:bool=False

class FrameRevisionIndex:
    def __setattr__(self,key,value):
        if getattr(self,'_sealed',False):raise AttributeError('immutable prepared source revision')
        object.__setattr__(self,key,value)
    def __init__(self,old,blobs,*,expected_source,expected_owner):
        if type(old)is not OrderedFrameStore:raise ValueError('verified old ordered owner required')
        old._require(expected_source,expected_owner);blobs=tuple(blobs)
        if not blobs or len(blobs)>2**32-1:raise ValueError('bounded frame inventory')
        self.old=old;self.blobs=blobs;rows=[];keys=[];frames=[]
        for i,blob in enumerate(blobs):
            # Full source-witness check once, never trust a blob's row list.
            old.decode(blob,expected_source=expected_source,expected_owner=expected_owner);r=np.frombuffer(blob[HEAD.size+96:-32],dtype='<u2').copy();r=_freeze(r);rows.append(r);u=np.unique(r);keys.append(u);frames.append(np.full(len(u),i,dtype=np.uint32))
        key=np.concatenate(keys);f=np.concatenate(frames);order=np.argsort(key,kind='stable');counts=np.bincount(key,minlength=len(old.ids));self.post=_freeze(f[order]);self.offsets=_freeze(np.r_[0,np.cumsum(counts)].astype(np.int64));self.rows=tuple(rows);self._sealed=True
    def bytes(self):return self.post.nbytes+self.offsets.nbytes+sum(r.nbytes for r in self.rows)
    def revise(self,new,*,expected_new_source,expected_new_owner,strategy='inverse'):
        if type(new)is not OrderedFrameStore:raise ValueError('verified new source owner required')
        new._require(expected_new_source,expected_new_owner);old=self.old
        row=np.searchsorted(new.ids,old.ids);safe=np.minimum(row,len(new.ids)-1);exists=(row<len(new.ids))&(new.ids[safe]==old.ids);changed=~exists|np.any(new.bins[safe]!=old.bins,axis=(1,2));hits=np.flatnonzero(changed)
        affected=np.zeros(len(self.blobs),dtype=bool)
        if strategy=='inverse':
            for k in hits:affected[self.post[self.offsets[k]:self.offsets[k+1]]]=True
        elif strategy=='scan':
            groups={}
            for i,r in enumerate(self.rows):groups.setdefault(len(r),[]).append(i)
            for n,ids in groups.items():affected[ids]=changed[np.stack([self.rows[i]for i in ids])].any(-1)
        else:raise ValueError('explicit inverse or row scan strategy')
        out=[]
        for i,(blob,r)in enumerate(zip(self.blobs,self.rows)):
            if affected[i]:out.append(None);continue
            if np.any(changed[r]):raise ValueError('inverse dependency index mismatch')
            # The old address digest is exact and source content was verified
            # at prepare; all referenced rows now proven unchanged by diff.
            # Only owner, generation and row references change.
            nrows=row[r].astype('<u2');body=HEAD.pack(MAGIC,len(r))+bytes.fromhex(new.source)+bytes.fromhex(new.owner)+blob[HEAD.size+64:HEAD.size+96]+nrows.tobytes();out.append(body+sha256(body).digest())
        return RevisionResult(old.owner,new.owner,new.source,int(changed.sum()),tuple(map(int,np.flatnonzero(affected))),tuple(out))
