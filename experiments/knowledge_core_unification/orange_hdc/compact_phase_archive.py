"""Canonical detached compact phase snapshot chain, exact absolute bitwise XOR."""
import hashlib,struct,zlib,sys
from pathlib import Path
import numpy as np
import torch
from native_flat_scope import require,t_sha
from sparse_credit_ledger import fetch,initial_columns,full_digest
from layered_projector import merge
from native_credit_ledger import write_new,sha,digest
MAGIC=b'ORHDC209'
HEAD=struct.Struct('<8sBB32s32s32s')
FRAME=struct.Struct('<HII32s32s32s')
D=516;V=50257;CAP=4096
MAX=64*1024*1024
def empty():return torch.empty(0,dtype=torch.int64),torch.empty((D,0),dtype=torch.float32)
def candidate(base,c,v,ids,new):
    a,b=merge(c,v,ids,new.contiguous());keep=(b.view(torch.int32)!=initial_columns(base,a).view(torch.int32)).any(0);return a[keep].contiguous(),b[:,keep].contiguous()
def encode(base,snapshots,source_sha,ledger_sha,initial_sha,phase_pins,incremental=True):
    require(sys.byteorder=='little' and type(incremental)is bool and 1<=len(snapshots)==len(phase_pins)<=3,'fixed native phase archive profile')
    c,v=empty();require(full_digest(base,c,v)==initial_sha,'exact initial compact source proof')
    raw=bytearray(HEAD.pack(MAGIC,1,int(incremental),sha(source_sha),sha(ledger_sha),sha(initial_sha)));prev=initial_sha;rows=[]
    for i,((cc,vv),child) in enumerate(zip(snapshots,phase_pins)):
      if not incremental:c,v=empty();prev=initial_sha
      ids=torch.cat((c,cc)).unique(sorted=True);old=fetch(base,c,v,ids);new=fetch(base,cc,vv,ids);keep=(old.view(torch.int32)!=new.view(torch.int32)).any(0);ids=ids[keep].contiguous();old=old[:,keep].contiguous();new=new[:,keep].contiguous()
      require(len(ids)<=CAP and full_digest(base,cc,vv)==child,'exact original phase W commitment')
      xor=np.bitwise_xor(old.numpy().view(np.uint32),new.numpy().view(np.uint32));plane=xor.view(np.uint8).reshape(D,len(ids),4).transpose(2,0,1).copy()
      body=np.asarray(ids,dtype='<u2').tobytes()+plane.tobytes();packed=zlib.compress(body,9);raw.extend(FRAME.pack(len(ids),len(body),len(packed),sha(prev),sha(child),hashlib.sha256(body).digest()));raw.extend(packed)
      rows.append(dict(phase=i,changed_columns=len(ids),raw_bytes=len(body),compressed_bytes=len(packed)));c,v=cc,vv;prev=child
    require(len(raw)<=MAX,'bounded phase snapshot archive')
    return bytes(raw),rows
def decode(base,raw,expected_sha,source_sha,ledger_sha,initial_sha,phase_pins):
    require(type(raw)is bytes and 0<len(raw)<=MAX and digest(raw)==expected_sha and len(raw)>=HEAD.size,'external exact phase archive proof')
    magic,version,inc,source,ledger,init=HEAD.unpack_from(raw)
    require(magic==MAGIC and version==1 and inc in(0,1) and source.hex()==source_sha and ledger.hex()==ledger_sha and init.hex()==initial_sha and 1<=len(phase_pins)<=3,'exact source/ledger/archive format')
    c,v=empty();require(full_digest(base,c,v)==initial_sha,'exact initial source compact W');prev=initial_sha;pos=HEAD.size;out=[]
    for i,child in enumerate(phase_pins):
      if not inc:c,v=empty();prev=initial_sha
      require(pos+FRAME.size<=len(raw),'complete frame');n,sz,cs,parent,pin,bodysha=FRAME.unpack_from(raw,pos);pos+=FRAME.size
      require(0<=n<=CAP and sz==n*(2+D*4)and 0<cs<=MAX and pos+cs<=len(raw)and parent.hex()==prev and pin.hex()==child,'bounded exact phase frame and lineage')
      d=zlib.decompressobj();body=d.decompress(raw[pos:pos+cs],sz+1);pos+=cs
      require(len(body)==sz and d.eof and not d.unused_data and not d.unconsumed_tail and hashlib.sha256(body).digest()==bodysha,'bounded exact compressed phase payload')
      ids=torch.from_numpy(np.frombuffer(body[:n*2],dtype='<u2').astype(np.int64));require(len(ids)==n and (not n or bool((ids<V).all()))and (n<2 or bool((ids[1:]>ids[:-1]).all())),'ordered unique actual changed columns')
      old=fetch(base,c,v,ids);xb=np.frombuffer(body[n*2:],dtype=np.uint8).reshape(4,D,n).transpose(1,2,0).copy().view(np.uint32).reshape(D,n);new=torch.from_numpy(np.bitwise_xor(old.numpy().view(np.uint32),xb).view(np.float32).copy())
      require(bool(torch.isfinite(new).all()),'finite exact archive columns')
      c,v=candidate(base,c,v,ids,new);require(full_digest(base,c,v)==child,'exact original phase W streamed digest')
      out.append((c.clone(),v.clone()));prev=child
    require(pos==len(raw),'no trailing phase archive data');return out
def load(base,path,expected_sha,source_sha,ledger_sha,initial_sha,phase_pins):
    p=Path(path);require(p.is_file()and 0<p.stat().st_size<=MAX,'bounded phase archive path')
    with p.open('rb')as f:raw=f.read(MAX+1)
    return decode(base,raw,expected_sha,source_sha,ledger_sha,initial_sha,phase_pins)
