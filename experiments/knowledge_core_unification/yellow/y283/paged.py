"""Page-local stable moments, preserving exact source lineage and fixed Theta."""
from __future__ import annotations
from dataclasses import dataclass
import struct
import numpy as np
from ..y276.bank import canonical
from ..y281.moments import TransitionMemory,Node,moments,update,H,frozen

@dataclass(frozen=True,slots=True)
class Entry:
    meta:tuple
    x:object
    y:object
    h:bytes

class PagedMemory(TransitionMemory):
    """Moment matrices only on pages and their ancestors, not each source.
    Projected source rows stay local in bounded pages; full raw evidence remains external.
    """
    def __init__(self,owner,role,theta,capacity=32,page_size=32):
        super().__init__(owner,role,theta,capacity)
        if type(page_size) is not int or not 1<=page_size<=256:raise ValueError('page size')
        self.page_size=page_size;pages=(capacity+page_size-1)//page_size;self.page_capacity=1<<(pages-1).bit_length()
        self._scope=H(b'Y283-page-scope'+self._scope+struct.pack('>I',page_size));self._pages={}
    def _stage(self,slot,entry):
        pi,offset=divmod(slot,self.page_size);page=dict(self._pages.get(pi,{}));page[offset]=entry
        active=[e for _,e in sorted(page.items()) if e.x is not None]
        m=moments(np.concatenate([e.x for e in active]),np.concatenate([e.y for e in active])) if active else None
        h=H(b'Y283-page'+b''.join(struct.pack('>I',i)+e.h for i,e in sorted(page.items())))
        node=Node(None,None,m,h)
        return pi,page,update(self._tree,0,self.page_capacity,pi,node)
    def replace(self,source,revision,receipt,x,y,*,expected_root):
        with self._lock:
            if expected_root!=self.root:raise ValueError('stale root')
            if not isinstance(source,str) or not source or not isinstance(receipt,str) or not receipt or type(revision) is not int or revision<0:raise ValueError('source receipt')
            old=self._lineage.get(source);expected=0 if old is None else old[0]+1
            if revision!=expected:raise ValueError('source revision')
            slot=self._slots.get(source,len(self._slots))
            if slot>=self.limit:raise ValueError('source registry full')
            a=np.asarray(x,float);b=np.asarray(y,float)
            if a.ndim!=2 or a.shape!=b.shape or a.shape[1]!=self.theta.shape[0] or not 1<=len(a)<=1024 or not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError('source frames')
            meta=(source,revision,receipt,True);mb=canonical(meta)
            h=H(b'Y281-leaf'+struct.pack('>III',len(mb),*a.shape)+mb+np.asarray(a,dtype='<f8').tobytes()+np.asarray(b,dtype='<f8').tobytes())
            z=Entry(meta,frozen(a@self.theta),frozen(b@self.theta),h);pi,page,tree=self._stage(slot,z)
            self._tree=tree;self._pages[pi]=page;self._slots[source]=slot;self._lineage[source]=(revision,receipt,True);self._issued.clear()
            return self.root
    def revoke(self,source,revision,receipt,*,expected_root):
        with self._lock:
            if expected_root!=self.root or self._lineage.get(source)!=(revision,receipt,True):raise ValueError('stale source')
            meta=(source,revision,receipt,False);z=Entry(meta,None,None,H(b'Y281-tomb'+canonical(meta)))
            pi,page,tree=self._stage(self._slots[source],z)
            self._tree=tree;self._pages[pi]=page;self._lineage[source]=(revision,receipt,False);self._issued.clear()
            return self.root
