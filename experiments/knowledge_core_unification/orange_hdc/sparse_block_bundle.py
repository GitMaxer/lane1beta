"""Compact modular sparse block code, same exact revision/authority contract."""
from __future__ import annotations
import hashlib,json
from dataclasses import asdict
import numpy as np
from versioned_bundle import VersionedBundle,Key,require

def atom(seed,domain,value,blocks,width):
    h=hashlib.sha256(json.dumps([seed,'sbc',blocks,width,domain,value],separators=(',',':'),ensure_ascii=False).encode()).digest()
    g=np.random.default_rng(int.from_bytes(h[:16],'little'))
    return g.integers(0,width,size=blocks,dtype=np.uint16).astype(np.uint8 if width<=256 else np.uint16)

def bind(a,b,width):return (a.astype(np.int32)+b.astype(np.int32))%width
def unbind(a,b,width):return (a.astype(np.int32)-b.astype(np.int32))%width

class SparseBlockBundle(VersionedBundle):
    def __init__(self,seed,blocks,width,vocab,shards=1,route='hash',cap=None,allow_growth=False):
        require(type(seed)is int and type(blocks)is int and blocks>0 and type(width)is int and 2<=width<=65536 and type(vocab)is int and vocab>1 and type(shards)is int and shards>0,'shape')
        require(route in ('hash','balanced')and(cap is None or(type(cap)is int and cap>0))and type(allow_growth)is bool,'routing')
        self.seed=seed;self.blocks=blocks;self.width=width;self.d=blocks*width;self.vocab=vocab;self.route=route;self.cap=cap;self.allow_growth=allow_growth
        self.book=np.stack([atom(seed,'pointer',i,blocks,width)for i in range(vocab)]);self.book_float=np.empty(0,dtype=np.float32)
        require(len({v.tobytes()for v in self.book})==vocab,'pointer code collision')
        self.bundles=[np.zeros(self.d,dtype=np.uint16)for _ in range(shards)];self.loads=[0 for _ in range(shards)]
        self.directory={};self.tombstones={};self.epoch=0
    def _query_code(self,k):
        require(type(k)is Key,'typed synthetic key')
        q=np.zeros(self.blocks,dtype=np.int32)
        for domain,v in asdict(k).items():q=bind(q,atom(self.seed,domain,v,self.blocks,self.width),self.width)
        return q
    def _binding_code(self,kc,p):
        ix=bind(kc,self.book[p],self.width)
        out=np.zeros(self.d,dtype=np.int8);out[np.arange(self.blocks)*self.width+ix]=1
        return out
    def _checked(self,v):
        b=v.astype(np.int64)
        require(np.all(b>=0)and np.all(b<=np.iinfo(np.uint16).max),'sparse counter overflow/underflow')
        return b.astype(np.uint16)
    def _score_code(self,q,kc):
        require(q.shape==(self.d,),'expanded block counts')
        positions=bind(self.book,kc[None,:],self.width)
        score=q.reshape(self.blocks,self.width)[np.arange(self.blocks)[None,:],positions].sum(axis=1,dtype=np.int64)
        require(np.all(np.abs(score)<2**53),'exact score bound')
        return score.astype(np.float64)
    def hard_choice(self,k,rev):
        """Diagnostic lossy block WTA, no authorization or raw result to speech."""
        e=self.directory.get(k);require(e is not None and e.revision==rev,'source revision')
        q=self.bundles[e.shard].reshape(self.blocks,self.width)
        unbound=unbind(q.argmax(1),self._query_code(k),self.width)
        return int((self.book==unbound[None,:]).sum(1).argmax())
