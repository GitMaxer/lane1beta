"""Research-only bounded checkpoint cache for same-owner packed resource shadow."""
from __future__ import annotations
from collections import OrderedDict
import hashlib
from .resource_column_archive import HEADER,digest
from .packed_resource_checkpoint import pack_state,restore_state

class ResourceCheckpointCache:
    def __init__(self,max_bytes):
        if type(max_bytes) is not int or max_bytes<128:raise ValueError("invalid checkpoint budget")
        self.max_bytes=max_bytes;self.entries=OrderedDict();self.bytes=0;self.peak=0;self.evictions=0;self.hits=0;self.misses=0;self.skipped=0
    def capture(self,owner,state,mask):
        if type(owner) is not str or not owner:raise ValueError("invalid checkpoint owner")
        try:blob=pack_state(state,mask)
        except ValueError:self.skipped+=1;return False
        _,_,_,_,_,md,ud=HEADER.unpack_from(blob);key=(owner,md,ud)
        if key in self.entries:self.entries.move_to_end(key);return True
        if len(blob)>self.max_bytes:self.skipped+=1;return False
        while self.bytes+len(blob)>self.max_bytes:
            _,old=self.entries.popitem(last=False);self.bytes-=len(old);self.evictions+=1
        self.entries[key]=blob;self.bytes+=len(blob);self.peak=max(self.peak,self.bytes);return True
    def restore(self,owner,native_u,mask):
        key=(owner,digest(mask),digest(native_u));blob=self.entries.get(key)
        if blob is None:self.misses+=1;return None
        self.entries.move_to_end(key);self.hits+=1
        return restore_state(blob,mask,hashlib.sha256(blob).hexdigest())
