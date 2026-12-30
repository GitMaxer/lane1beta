"""Bounded indexed exact historical compact W snapshots; explicit checkpoints."""
import hashlib,struct,zlib,sys,weakref
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import torch
from native_flat_scope import require,t_sha
from sparse_credit_ledger import fetch,full_digest
from compact_phase_archive import empty,candidate,D,V,CAP,MAX
from native_credit_ledger import sha,digest
MAGIC=b'ORHDC216'
HEAD=struct.Struct('<8sBHH32s32s32s')
FRAME=struct.Struct('<hHII32s32s32s')
_OPEN=weakref.WeakSet()
@dataclass(frozen=True,eq=False)
class Index:
    raw:bytes;source_sha:str;ledger_sha:str;initial_sha:str;stride:int;pins:tuple;frames:tuple
def encode(base,snapshots,source_sha,ledger_sha,initial_sha,pins,stride):
    require(sys.byteorder=='little' and type(stride)is int and 1<=stride<=len(snapshots)==len(pins)<=128,'bounded actual snapshot checkpoint stride')
    c,v=empty();require(full_digest(base,c,v)==initial_sha,'exact initial compact source')
    out=bytearray(HEAD.pack(MAGIC,1,len(pins),stride,sha(source_sha),sha(ledger_sha),sha(initial_sha)));rows=[]
    for i,((cc,vv),child) in enumerate(zip(snapshots,pins)):
      parent=i-1 if i%stride else -1
      if parent==-1:c,v=empty()
      ph=initial_sha if parent==-1 else pins[parent]
      ids=torch.cat((c,cc)).unique(sorted=True);old=fetch(base,c,v,ids);new=fetch(base,cc,vv,ids);keep=(old.view(torch.int32)!=new.view(torch.int32)).any(0);ids=ids[keep].contiguous();old=old[:,keep].contiguous();new=new[:,keep].contiguous()
      require(len(ids)<=CAP and full_digest(base,cc,vv)==child,'exact original actual indexed snapshot')
      xor=np.bitwise_xor(old.numpy().view(np.uint32),new.numpy().view(np.uint32));plane=xor.view(np.uint8).reshape(D,len(ids),4).transpose(2,0,1).copy();payload=np.asarray(ids,dtype='<u2').tobytes()+plane.tobytes();packed=zlib.compress(payload,9)
      out.extend(FRAME.pack(parent,len(ids),len(payload),len(packed),sha(ph),sha(child),hashlib.sha256(payload).digest()));out.extend(packed)
      rows.append(dict(frame=i,parent=parent,changed_columns=len(ids),compressed_bytes=len(packed)));c,v=cc,vv
    require(len(out)<=MAX,'bounded complete indexed snapshot archive');return bytes(out),rows
def open_index(raw,expected_sha,source_sha,ledger_sha,initial_sha,pins):
    require(type(raw)is bytes and 0<len(raw)<=MAX and digest(raw)==expected_sha and len(raw)>=HEAD.size,'external exact indexed archive commitment')
    magic,version,n,stride,source,ledger,init=HEAD.unpack_from(raw)
    require(magic==MAGIC and version==1 and 1<=stride<=n==len(pins)<=128 and source.hex()==source_sha and ledger.hex()==ledger_sha and init.hex()==initial_sha,'canonical exact indexed source and frame count')
    pos=HEAD.size;frames=[]
    for i,child in enumerate(pins):
      require(pos+FRAME.size<=len(raw),'complete frame metadata');parent,cols,sz,cs,ph,ch,bs=FRAME.unpack_from(raw,pos);pos+=FRAME.size
      expected_parent=i-1 if i%stride else -1;expected_ph=initial_sha if parent==-1 else pins[parent]if 0<=parent<i else None
      require(parent==expected_parent and expected_ph==ph.hex() and ch.hex()==child and 0<=cols<=CAP and sz==cols*(2+D*4)and 0<cs<=MAX and pos+cs<=len(raw),'exact indexed canonical parent/frame bounds')
      frames.append((parent,cols,sz,pos,cs,bs));pos+=cs
    require(pos==len(raw),'no trailing indexed phase bytes');z=Index(raw,source_sha,ledger_sha,initial_sha,stride,tuple(pins),tuple(frames));_OPEN.add(z);return z
def apply_frame(base,c,v,index,i):
    parent,n,sz,pos,cs,bs=index.frames[i];d=zlib.decompressobj();payload=d.decompress(index.raw[pos:pos+cs],sz+1)
    require(len(payload)==sz and d.eof and not d.unused_data and not d.unconsumed_tail and hashlib.sha256(payload).digest()==bs,'exact bounded indexed compressed data')
    ids=torch.from_numpy(np.frombuffer(payload[:n*2],dtype='<u2').astype(np.int64));require(len(ids)==n and (not n or bool((ids<V).all()))and (n<2 or bool((ids[1:]>ids[:-1]).all())),'ordered unique indexed columns')
    old=fetch(base,c,v,ids);xb=np.frombuffer(payload[n*2:],dtype=np.uint8).reshape(4,D,n).transpose(1,2,0).copy().view(np.uint32).reshape(D,n);new=torch.from_numpy(np.bitwise_xor(old.numpy().view(np.uint32),xb).view(np.float32).copy())
    require(bool(torch.isfinite(new).all()),'finite decoded indexed values');c,v=candidate(base,c,v,ids,new);require(full_digest(base,c,v)==index.pins[i],'exact original indexed full W digest');return c,v
def seek(base,index,i):
    require(type(index)is Index and index in _OPEN and type(i)is int and 0<=i<len(index.frames),'bounded indexed random seek')
    c,v=empty();require(full_digest(base,c,v)==index.initial_sha,'exact initial receiver W')
    start=i//index.stride*index.stride
    for j in range(start,i+1):c,v=apply_frame(base,c,v,index,j)
    return c,v,i-start+1
def verify_all(base,index):
    require(type(index)is Index and index in _OPEN,'externally opened immutable indexed snapshot');c,v=empty();require(full_digest(base,c,v)==index.initial_sha,'exact initial receiver W')
    out=[]
    for i,(par,*_)in enumerate(index.frames):
      if par==-1:c,v=empty()
      c,v=apply_frame(base,c,v,index,i);out.append((c.clone(),v.clone()))
    return out

def load_index(path,expected_sha,source_sha,ledger_sha,initial_sha,pins):
    p=Path(path);require(p.is_file()and 0<p.stat().st_size<=MAX,'bounded exact indexed snapshot file')
    with p.open('rb')as f:raw=f.read(MAX+1)
    return open_index(raw,expected_sha,source_sha,ledger_sha,initial_sha,pins)
