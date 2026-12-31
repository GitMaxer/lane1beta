"""M438 low-memory exact batch revision: zero-copy packed row scan.
No persistent reverse posting or duplicate row inventory. Verify every
archive once, retain immutable bytes + compact length-group frame IDs.
For revision, transiently decode only packed row references, check exact
source codebook diff, rewrite unchanged owner stamps, refuse affected rows.
"""
from hashlib import sha256
import numpy as np
from .ordered_frame_archive import OrderedFrameStore,HEAD,MAGIC
from .frame_revision_index import RevisionResult
from .harmonic_sparse_postings import _freeze

class LeanFrameRevision:
    def __setattr__(self,key,value):
        if getattr(self,'_sealed',False):raise AttributeError('immutable prepared source revision')
        object.__setattr__(self,key,value)
    def __delattr__(self,key):
        if getattr(self,'_sealed',False):raise AttributeError('immutable prepared source revision')
        object.__delattr__(self,key)
    def __init__(self,old,blobs,*,expected_source,expected_owner):
        if type(old)is not OrderedFrameStore:raise ValueError('verified old ordered owner required')
        old._require(expected_source,expected_owner);self.old=old;self.blobs=tuple(blobs);groups={}
        if not self.blobs or len(self.blobs)>2**32-1:raise ValueError('bounded frame inventory')
        for i,b in enumerate(self.blobs):
            r=old.decode(b,expected_source=expected_source,expected_owner=expected_owner);groups.setdefault(len(r.token_ids),[]).append(i)
        self.groups=tuple((n,_freeze(np.asarray(ids,dtype=np.uint32)))for n,ids in sorted(groups.items()));self._sealed=True
    def bytes(self):return sum(v.nbytes+4 for n,v in self.groups)
    def revise(self,new,*,expected_new_source,expected_new_owner):
        if type(new)is not OrderedFrameStore:raise ValueError('verified new source owner required')
        new._require(expected_new_source,expected_new_owner);old=self.old;row=np.searchsorted(new.ids,old.ids);safe=np.minimum(row,len(new.ids)-1);exists=(row<len(new.ids))&(new.ids[safe]==old.ids);changed=~exists|np.any(new.bins[safe]!=old.bins,axis=(1,2));out=[None]*len(self.blobs);affected=np.zeros(len(out),dtype=bool)
        for n,ids in self.groups:
            # Views on original immutable blob bytes, no persistent row copy.
            # Bound temporary matrix to <=256 frames for large inventories.
            for i in range(0,len(ids),256):
                ii=ids[i:i+256];rr=np.stack([np.frombuffer(self.blobs[j],dtype='<u2',count=n,offset=HEAD.size+96)for j in ii]);hit=changed[rr].any(-1);affected[ii]=hit
                for k,r in zip(ii[~hit],rr[~hit]):
                    blob=self.blobs[k];body=HEAD.pack(MAGIC,n)+bytes.fromhex(new.source)+bytes.fromhex(new.owner)+blob[HEAD.size+64:HEAD.size+96]+row[r].astype('<u2').tobytes();out[k]=body+sha256(body).digest()
        return RevisionResult(old.owner,new.owner,new.source,int(changed.sum()),tuple(map(int,np.flatnonzero(affected))),tuple(out))
