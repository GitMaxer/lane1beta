"""M356 sparse fixed-address Merkle source-version index.
Different explicit source-pin format from canonical flat lex digest.
Only current observed record/tombstone leaves; empty identities committed
by fixed atlas pin and size. Process-local owner stages one leaf+ancestor
path. No claim of external authentication or durable history.
"""
from hashlib import sha256
from dataclasses import dataclass
def _h(x):return sha256(x).digest()
def record_leaf(sid,digest):
    return _h(b'lex-record-v1\0'+sid.encode()+b'\0'+digest.encode())
def tombstone_leaf(sid):return _h(b'lex-retired-v1\0'+sid.encode())
def _join(a,b):return _h(b'lex-node-v1\0'+a+b)
@dataclass(frozen=True)
class MerkleStage:
    old_root:bytes
    new_root:bytes
    updates:tuple
class LexicalMerkleIndex:
    def __init__(self,size,entries):
        if type(size)is not int or size<2:raise ValueError('bounded atlas size')
        self.size=size;self.height=(size-1).bit_length();self._defaults=[_h(b'lex-empty-v1')]
        for _ in range(self.height):self._defaults.append(_join(self._defaults[-1],self._defaults[-1]))
        self._nodes={}
        level=set()
        for i,v in entries:
            if type(i)is not int or not 0<=i<size or type(v)is not bytes or len(v)!=32 or i in level:raise ValueError('unique observed lexical leaf')
            self._nodes[(0,i)]=v;level.add(i)
        for h in range(1,self.height+1):
            level={i//2 for i in level}
            for i in level:
                v=_join(self._get(h-1,i*2),self._get(h-1,i*2+1))
                if v!=self._defaults[h]:self._nodes[(h,i)]=v
    def _get(self,h,i):return self._nodes.get((h,i),self._defaults[h])
    @property
    def root(self):return self._get(self.height,0)
    @property
    def node_count(self):return len(self._nodes)
    def stage(self,i,value):
        if type(i)is not int or not 0<=i<self.size or type(value)is not bytes or len(value)!=32:raise ValueError('bounded observed lexical leaf')
        x=i;v=value;updates=[(0,x,v)]
        for h in range(1,self.height+1):
            sibling=self._get(h-1,x^1);v=_join(sibling,v) if x&1 else _join(v,sibling);x//=2;updates.append((h,x,v))
        return MerkleStage(self.root,v,tuple(updates))
    def commit(self,stage):
        if type(stage)is not MerkleStage or stage.old_root!=self.root or not stage.updates or stage!=self.stage(stage.updates[0][1],stage.updates[0][2]):raise ValueError('current staged lexical Merkle mutation')
        for h,i,v in stage.updates:
            if v==self._defaults[h]:self._nodes.pop((h,i),None)
            else:self._nodes[(h,i)]=v
        assert self.root==stage.new_root
