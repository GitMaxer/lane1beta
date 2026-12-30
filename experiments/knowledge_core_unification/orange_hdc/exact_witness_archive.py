"""Bounded detached exact FP32 witness archive, no live source authority."""
import hashlib,json,struct,zlib
import numpy as np
import torch
from ziwago.organism.trainer_handoff import data_sha256
from osc_recognition import require
MAGIC=b'LANE-HDC-WITNESS\x01';MAX_ROWS=4096;MAX_D=4096;MAX_BYTES=64*1024**2;MAX_HEADER=4*1024**2
MODES=('raw','zlib','shuffle','xor_first','xor_prev','xor_first_shuffle','xor_prev_shuffle')

def j(x):return json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=True,allow_nan=False).encode('ascii')
def hex64(x):return type(x)is str and len(x)==64 and all(y in '0123456789abcdef'for y in x)

def encode_payload(a,mode):
 require(type(a)is np.ndarray and a.dtype==np.float32 and a.ndim==2 and 0<len(a)<=MAX_ROWS and 0<a.shape[1]<=MAX_D and a.nbytes<=MAX_BYTES and mode in MODES,'bounded exact feature tensor');z=np.ascontiguousarray(a,dtype='<f4').view('<u4').copy()
 if mode.startswith('xor_first'):z[1:]^=z[:1]
 if mode.startswith('xor_prev'):z[1:]^=z[:-1].copy()
 raw=z.view(np.uint8)
 if 'shuffle'in mode:raw=raw.reshape(-1,4).T.copy()
 b=raw.tobytes();return b if mode=='raw'else zlib.compress(b,6)

def decode_payload(b,n,d,mode):
 require(type(b)is bytes and mode in MODES and type(n)is int and type(d)is int and 0<n<=MAX_ROWS and 0<d<=MAX_D and n*d*4<=MAX_BYTES,'bounded payload extent');size=n*d*4
 if mode=='raw':raw=b
 else:
  q=zlib.decompressobj();raw=q.decompress(b,size+1);require(q.eof and not q.unused_data and not q.unconsumed_tail,'complete bounded compressed payload')
 require(len(raw)==size,'exact payload bytes');z=np.frombuffer(raw,dtype=np.uint8)
 if 'shuffle'in mode:z=z.reshape(4,-1).T.copy().reshape(-1)
 z=z.copy().view('<u4').reshape(n,d)
 if mode.startswith('xor_first'):z[1:]^=z[:1]
 if mode.startswith('xor_prev'):z=np.bitwise_xor.accumulate(z,axis=0,dtype=np.uint32)
 return z.astype('<u4',copy=False).view('<f4').copy()

def frame(a,rows,source,mode):
 require(hex64(source)and type(rows)is list and len(rows)==len(a)and len({r['id']for r in rows})==len(rows),'complete unique archive receipt IDs')
 for x,r in zip(a,rows,strict=True):require(type(r)is dict and set(r)=={'id','feature_sha'}and type(r['id'])is str and 0<len(r['id'])<=512 and hex64(r['feature_sha'])and data_sha256(torch.from_numpy(x.copy()))==r['feature_sha'],'exact native feature receipt')
 h=j(dict(source=source,mode=mode,n=len(a),d=a.shape[1],rows=rows));require(len(h)<=MAX_HEADER,'bounded header');p=encode_payload(a,mode);body=MAGIC+struct.pack('>I',len(h))+h+p;return body+hashlib.sha256(body).digest(),len(h),len(p)

def restore(raw,pin,source):
 require(type(raw)is bytes and len(MAGIC)+4+32<len(raw)<=MAX_HEADER+MAX_BYTES+1024*1024 and hex64(pin)and hex64(source),'bounded expected frame/source');body,dig=raw[:-32],raw[-32:];require(body.startswith(MAGIC)and hashlib.sha256(body).digest()==dig and dig.hex()==pin,'exact external frame pin');n=struct.unpack('>I',body[len(MAGIC):len(MAGIC)+4])[0];off=len(MAGIC)+4;require(0<n<=MAX_HEADER and off+n<=len(body),'bounded metadata');h=json.loads(body[off:off+n]);require(type(h)is dict and set(h)=={'source','mode','n','d','rows'}and j(h)==body[off:off+n]and h['source']==source,'exact source/metadata');a=decode_payload(body[off+n:],h['n'],h['d'],h['mode']);check,_,_=frame(a,h['rows'],source,h['mode']);require(check==raw,'exact canonical receiver and receipts');return a,h['rows']
