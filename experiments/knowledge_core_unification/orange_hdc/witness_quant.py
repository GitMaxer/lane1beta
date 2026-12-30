"""Deterministic bounded low-bit witness transport; not native feature proof."""
import numpy as np
from osc_recognition import require

def pack(x,bits):
 require(bits in(2,4,8)and isinstance(x,np.ndarray)and x.dtype==np.int16 and x.ndim==1 and 0<len(x)<=65536,'bounded quantization codes');maxv=(1<<(bits-1))-1;require(np.all(abs(x)<=maxv),'valid symmetric codes');n=8//bits;z=np.zeros(((len(x)+n-1)//n)*n,dtype=np.uint8);z[:len(x)]=(x+maxv).astype(np.uint8);z=z.reshape(-1,n);return np.bitwise_or.reduce(z<<(np.arange(n,dtype=np.uint8)*bits),axis=1).tobytes()

def unpack(raw,n,bits):
 require(bits in(2,4,8)and type(raw)is bytes and 0<n<=65536,'bounded packed data');k=8//bits;require(len(raw)==(n+k-1)//k,'exact packed extent');z=np.frombuffer(raw,dtype=np.uint8);v=((z[:,None]>>(np.arange(k,dtype=np.uint8)*bits))&((1<<bits)-1)).ravel();m=(1<<(bits-1))-1;require(np.all(v[:n]<=2*m)and np.all(v[n:]==0),'canonical packed symmetric/padding codes');return v[:n].astype(np.int16)-m

def quant(x,bits,u=None):
 x=np.asarray(x);require(x.dtype==np.float32 and x.ndim==1 and np.isfinite(x).all(),'exact source FP32 witness');a=None
 if u is not None:
  require(type(u)is np.ndarray and u.dtype==np.float32 and u.shape==x.shape and abs(np.linalg.norm(u.astype(np.float64))-1)<1e-6,'shared unit anchor');a=np.float32(x.astype(np.float64)@u.astype(np.float64));r=x.astype(np.float64)-float(a)*u.astype(np.float64)
 else:r=x.astype(np.float64)
 m=(1<<(bits-1))-1;scale=np.float32(max(float(np.max(abs(r)))/m,1e-30));require(np.isfinite(scale)and scale>0,'bounded finite scale');c=np.clip(np.rint(r/float(scale)),-m,m).astype(np.int16);raw=pack(c,bits);z=unpack(raw,len(x),bits);require(np.array_equal(z,c),'exact integer code decode');y=z.astype(np.float64)*float(scale)
 if a is not None:y+=float(a)*u.astype(np.float64)
 return y.astype(np.float32),len(raw)+4+(4 if u is not None else 0)
