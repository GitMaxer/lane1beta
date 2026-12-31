"""Bounded explicit byte archive for exact source-current compact TDR compile only."""
from pathlib import Path
import hashlib,json,os,struct,tempfile,time,threading,weakref
import numpy as np
import torch
import ziwago.cognition.language.tdr as tdr
from fast_compact_tdr import FastTDRWindow,fast_pin,packed_pin,_make_rows,CompactRows,CompactPostings,PackedIndex
from ziwago.organism.trainer_handoff import data_sha256
from osc_recognition import require
MAGIC=b'LANE-TDR-COMPILE\x01';MAX_HEADER=2_000_000;MAX_PAYLOAD=64*1024*1024

def _j(x):return json.dumps(x,sort_keys=True,ensure_ascii=True,separators=(',',':'),allow_nan=False).encode('ascii')
def _hex(x):return type(x)is str and len(x)==64 and all(c in '0123456789abcdef'for c in x)

def encode(window,e):
 require(type(window)is FastTDRWindow,'exact compact source window');window._check(e);i=window.index;arrays=[np.asarray(i._sdr_bits.offset,dtype='<i4'),np.asarray(i._sdr_bits.data,dtype='<u2'),np.asarray(i._inverted.offset,dtype='<i4'),np.asarray(i._inverted.data,dtype='<u2'),np.asarray(i._vsa.detach().numpy(),dtype='<f4')];payload=b''.join(a.tobytes(order='C')for a in arrays);header=dict(version=1,source=window.source,packed=window.packed,ids=list(window.ids),n_sdr=e.n_sdr,d_out=e.d_out,lengths=[int(a.size)for a in arrays]);raw=_j(header);require(len(raw)<=MAX_HEADER and len(payload)<=MAX_PAYLOAD,'archive bounds');frame=MAGIC+struct.pack('>I',len(raw))+raw+payload;digest=hashlib.sha256(frame).digest();window._check(e);return frame+digest,digest.hex()

def save(window,e,path):
 p=Path(path);require(not p.exists()and p.parent.is_dir(),'no-overwrite archive path');raw,digest=encode(window,e);tmp=None
 try:
  fd,tmp=tempfile.mkstemp(prefix='.tdr-',dir=p.parent)
  with os.fdopen(fd,'wb')as f:f.write(raw);f.flush();os.fsync(f.fileno())
  os.link(tmp,p)
  fd=os.open(p.parent,os.O_RDONLY|getattr(os,'O_DIRECTORY',0))
  try:os.fsync(fd)
  finally:os.close(fd)
  return digest,len(raw)
 finally:
  if tmp is not None:os.unlink(tmp)

def _parse(raw,expected,e):
 require(type(raw)is bytes and _hex(expected)and len(MAGIC)+4+32<len(raw)<=len(MAGIC)+4+MAX_HEADER+MAX_PAYLOAD+32,'bounded receiver archive');body,digest=raw[:-32],raw[-32:];require(hashlib.sha256(body).digest()==digest and digest.hex()==expected,'archive commitment mismatch');require(body.startswith(MAGIC),'archive format');n=struct.unpack('>I',body[len(MAGIC):len(MAGIC)+4])[0];require(0<n<=MAX_HEADER and len(body)>=len(MAGIC)+4+n,'bounded header');header=body[len(MAGIC)+4:len(MAGIC)+4+n];h=json.loads(header);require(_j(h)==header and type(h)is dict and set(h)=={'version','source','packed','ids','n_sdr','d_out','lengths'}and type(h['version'])is int and h['version']==1,'exact canonical archive header');require(_hex(h['source'])and _hex(h['packed'])and h['source']==fast_pin(e),'current encoder source mismatch');require(type(h['ids'])is list and 0<len(h['ids'])<=65536 and all(type(t)is int and t>=0 for t in h['ids'])and len(set(h['ids']))==len(h['ids']),'exact token inventory');ids=tuple(h['ids']);v=len(ids);require(type(h['n_sdr'])is int and h['n_sdr']==e.n_sdr and type(h['d_out'])is int and h['d_out']==e.d_out,'exact archive geometry');L=h['lengths'];require(type(L)is list and len(L)==5 and all(type(x)is int and 0<=x<=8_000_000 for x in L)and L[0]==v+1 and L[2]==e.n_sdr+1 and L[1]==L[3]and L[4]==v*e.d_out,'bounded CSR lengths');buf=body[len(MAGIC)+4+n:];require(len(buf)==sum(a*b for a,b in zip(L,(4,2,4,2,4))),'exact payload extent');arr=[];pos=0
 for size,dt in zip(L,('<i4','<u2','<i4','<u2','<f4')):
  a=np.frombuffer(buf,dtype=dt,count=size,offset=pos);pos+=a.nbytes;arr.append(a)
 ro,rd,po,pd,vec=arr;require(ro[0]==po[0]==0 and ro[-1]==po[-1]==len(rd) and np.all(np.diff(ro)>0)and np.all(np.diff(po)>=0)and np.max(rd)<e.n_sdr and np.max(pd)<v and np.isfinite(vec).all(),'exact CSR geometry')
 # Recompute inverse links; each row sorted unique by native convention.
 for i in range(v):require(np.all(np.diff(rd[ro[i]:ro[i+1]].astype(np.int32))>0),'row not strictly sorted')
 cols=np.repeat(np.arange(v,dtype=np.uint16),np.diff(ro));order=np.argsort(rd,kind='stable');counts=np.bincount(rd.astype(np.int64),minlength=e.n_sdr);want=np.concatenate(([0],np.cumsum(counts)));require(np.array_equal(want,po)and np.array_equal(cols[order],pd),'exact CSR inversion')
 i=object.__new__(PackedIndex);tdr.TokenCandidateIndex.__init__(i,e);i.token_ids=list(ids);i.token_to_col={t:j for j,t in enumerate(ids)};i._sdr_bits=_make_rows(CompactRows,ro.copy(),rd.copy());i._inverted=_make_rows(CompactPostings,po.copy(),pd.copy());i._vsa=torch.from_numpy(vec.copy().reshape(v,e.d_out));i._vsa_sha=data_sha256(i._vsa);require(packed_pin(i)==h['packed'],'exact packed source payload mismatch');w=object.__new__(FastTDRWindow);w.encoder=weakref.ref(e);w.tid=threading.get_ident();w.ids=ids;w.closed=False;w.broken=False;w.source=h['source'];w.index=i;w.packed=h['packed'];w.build_s=0.;w._check(e);return w

def load(path,e,expected):
 p=Path(path);limit=len(MAGIC)+4+MAX_HEADER+MAX_PAYLOAD+32;require(p.is_file()and p.stat().st_size<=limit,'bounded archive file')
 with p.open('rb')as f:raw=f.read(limit+1)
 require(len(raw)<=limit,'bounded archive file read');return _parse(raw,expected,e)
