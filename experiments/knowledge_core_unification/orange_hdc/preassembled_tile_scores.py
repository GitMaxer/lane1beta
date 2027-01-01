"""Detached immutable prepared aligned tile score, exact native lane arithmetic."""
import weakref,warnings
from typing import NamedTuple
import torch
from native_flat_scope import require
from immutable_layered_projector import Prepared,_REGISTRY,same,blob
from transition_base_scores import base_scores
class Tiles:
    __slots__=('__weakref__',)
class _TileData(NamedTuple):
    snapshot:object;main_cols:bytes;main_positions:bytes;main_mat:bytes;main_n:int;main_width:int
    tail_cols:bytes;tail_mat:bytes;tail_n:int
_REG=weakref.WeakKeyDictionary()
def view(b,dtype,shape):
    if not b:return torch.empty(shape,dtype=dtype)
    with warnings.catch_warnings():
      warnings.filterwarnings('ignore',message='The given buffer is not writable')
      return torch.frombuffer(b,dtype=dtype).reshape(shape)
def prepare(handle):
    require(type(handle)is Prepared and handle in _REGISTRY,'registered original prepared handle')
    p=_REGISTRY[handle];v=view(p.base_blob,torch.float32,(256,50257));cols=view(p.cols_blob,torch.int64,(p.n,));vals=view(p.values_blob,torch.float32,(516,p.n));last=50256
    cc=cols[cols<last];vv=vals[:,cols<last];tail=cols[cols>=last]
    if len(cc):
      blocks=(cc//16).unique(sorted=True);idx=(blocks[:,None]*16+torch.arange(16)[None,:]).flatten();mat=torch.zeros((516,len(idx)),dtype=torch.float32);mat[128:384]=v[:,idx];pos=torch.searchsorted(blocks,cc//16)*16+cc%16;mat[:,pos]=vv
    else:mat=torch.empty((516,0),dtype=torch.float32);pos=torch.empty(0,dtype=torch.int64)
    tailmat=torch.empty((516,0),dtype=torch.float32)
    if len(tail):
      tailmat=torch.zeros((516,1),dtype=torch.float32);tailmat[128:384]=v[:,last:];tailmat[:,tail-last]=vals[:,cols>=last]
    z=Tiles();_REG[z]=_TileData(p,blob(cc),blob(pos),blob(mat),len(cc),mat.shape[1],blob(tail),blob(tailmat),len(tail));return z
def score(handle,read,supplier):
    require(type(handle)is Tiles and handle in _REG,'registered immutable tile handle');t=_REG[handle];p=t.snapshot
    require(same(p,supplier()),'current external source receipt before tiled score')
    v=view(p.base_blob,torch.float32,(256,50257));out=base_scores(read,v)
    if t.main_n:
      cc=view(t.main_cols,torch.int64,(t.main_n,));pos=view(t.main_positions,torch.int64,(t.main_n,));mat=view(t.main_mat,torch.float32,(516,t.main_width));out[cc]=(read@mat)[pos];del cc,pos,mat
    if t.tail_n:
      cc=view(t.tail_cols,torch.int64,(t.tail_n,));mat=view(t.tail_mat,torch.float32,(516,1));out[cc]=(read@mat)[cc-50256];del cc,mat
    del v
    require(_REG.get(handle)is t and same(p,supplier()),'current external source receipt after tiled score')
    return out
def unique_logical_bytes(handles):
    seen={}
    for h in handles:
      require(type(h)is Tiles and h in _REG,'registered immutable tiles')
      t=_REG[h]
      # retained original snapshot includes compact base and original overlay bytes
      for b in (t.snapshot.base_blob,t.snapshot.cols_blob,t.snapshot.values_blob,t.main_cols,t.main_positions,t.main_mat,t.tail_cols,t.tail_mat):seen[id(b)]=len(b)
    return sum(seen.values())
