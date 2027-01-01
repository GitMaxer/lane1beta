"""Exact packed bipolar product score, no quantization, source-bound detached index."""
import numpy as np
from hashlib import sha256
from experiments.knowledge_core_unification.hkb.contract import require
from tiled28 import require_current,tiles,tile_ids,side_tile,tiled,digest_bytes
from search27 import canon,merge
MAX_GROUPS=16
def freeze(a):return np.frombuffer(np.ascontiguousarray(a).tobytes(),dtype=a.dtype).reshape(a.shape)
def pack_rows(v):
 require(v.ndim==2 and v.shape[1]%64==0 and np.isin(v,(-1,1)).all(),'bipolar packed index')
 x=np.packbits(v<0,axis=1,bitorder='little');return x.view('<u8').reshape(len(v),-1)
def pack_mask(v):
 return np.packbits(v.astype(np.uint8),bitorder='little').view('<u8')
class Packed:
 def __init__(self,a,prior=None):
  a.current();self.a=a;self.state=a.state;self.manifest=a.manifest_sha;self.axes=a.axes;self.signatures=tuple(digest_bytes(x) for x in a.dims)
  reuse=(False,False)
  if prior is not None:
   prior.sealed();require(prior.a is a,'foreign prior packed index')
   reuse=(self.axes[:2]==prior.axes[:2] and self.signatures[:2]==prior.signatures[:2],self.axes[2]==prior.axes[2] and self.signatures[2]==prior.signatures[2])
  if reuse[0]:self.pair=prior.pair
  else:
   c=pack_rows(a.dims[0]);r=pack_rows(a.dims[1]);self.pair=freeze((c[:,None,:]^r[None,:,:]).reshape(-1,c.shape[1]))
  self.obj=prior.obj if reuse[1] else freeze(pack_rows(a.dims[2]));self.reuse=reuse
  self._issued=(self.a,self.state,self.manifest,self.axes,self.signatures,self.pair,self.obj);self.current()
 def sealed(self):
  v=self._issued;require(self.a is v[0] and self.state==v[1] and self.manifest==v[2] and self.axes==v[3] and self.signatures==v[4] and self.pair is v[5] and self.obj is v[6],'changed packed index')
 def current(self):
  self.sealed();self.a.current();require(self.a.state==self.state and self.a.manifest_sha==self.manifest and self.a.axes==self.axes,'stale source packed index')
 def bytes(self):return self.pair.nbytes+self.obj.nbytes
 def query(self,p):
  self.current();require_current(p);require(p.a is self.a,'foreign prepared packed query')
  width=self.a.m.width;values=np.zeros(width,float);values[p.ix]=p.y;weights=np.unique(abs(values[values!=0]))
  if len(weights)>MAX_GROUPS:
   r,c=tiled(p);return r,dict(fallback=True,weight_groups=len(weights),products=p.total(),coord_equivalent=p.total()*len(p.ix),word_ops=0,index_B=self.bytes())
  sign=pack_mask(values<0);groups=[]
  for weight in weights:
   m=abs(values)==weight;groups.append((float(weight),int(np.sum(m)),pack_mask(m)))
  result=canon([],[]);count=ops=0;no=len(self.obj)
  for t in tiles(p):
   p0,p1,o0,o1=t;ids=tile_ids(t,no);x=(self.pair[p0:p1,None,:]^self.obj[None,o0:o1,:]);x^=sign
   scores=side_tile(p,t).copy()
   for weight,n,mask in groups:
    mismatches=np.sum(np.bitwise_count(x&mask),axis=-1,dtype=np.int16).ravel()
    scores+=weight*(n-2*mismatches);ops+=len(ids)*self.pair.shape[1]
   result=merge(result,canon(ids,scores));count+=len(ids)
  require(count==p.total(),'incomplete packed product coverage');self.current();require_current(p)
  return result,dict(fallback=False,weight_groups=len(weights),products=count,coordinate_equivalent=count*len(p.ix),word_ops=ops,index_B=self.bytes())
