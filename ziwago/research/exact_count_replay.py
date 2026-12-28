"""Research-only lossless count-backed archive for native rate features."""
from __future__ import annotations
from hashlib import sha256
import struct
import numpy as np
import torch
class ExactCountReplay:
    def __init__(self,x,denominator,group=32):
        if (not isinstance(x,torch.Tensor) or x.ndim!=2 or len(x)==0 or x.dtype!=torch.float32 or not torch.isfinite(x).all()
            or type(denominator) is not int or not 1<=denominator<=65535 or group not in (8,16,32,64) or x.shape[1]%group):
            raise ValueError("invalid native rate receipts")
        self.shape=tuple(x.shape);self.denominator=denominator;self.group=group
        a=x.detach().cpu();count=(a.double()*denominator).round()
        if bool(((count<0)|(count>denominator)).any()) or not torch.equal(count.float()/denominator,a):
            raise ValueError("not exact native integer-count rate")
        c=count.numpy().astype(np.uint16).reshape(len(x),-1,group);self.widths=[];payload=[]
        for i in range(c.shape[1]):
            z=c[:,i,:];bits=int(z.max()).bit_length();self.widths.append(bits)
            for s in range(bits):payload.append(np.packbits((z>>s)&1,axis=-1,bitorder="little").tobytes())
        self.payload=b"".join(payload);self.widths=tuple(self.widths);self.source_sha256=sha256(a.contiguous().numpy().tobytes()).hexdigest();self.archive_sha256=self._digest()
    def _digest(self):
        return sha256(struct.pack("<IIII",*self.shape,self.denominator,self.group)+bytes(self.widths)+bytes.fromhex(self.source_sha256)+self.payload).hexdigest()
    def restore(self,source_sha256,archive_sha256):
        if source_sha256!=self.source_sha256 or archive_sha256!=self._digest():raise ValueError("archive binding mismatch")
        n,d=self.shape;out=np.zeros((n,d//self.group,self.group),np.uint16);stride=n*self.group//8;pos=0
        for i,w in enumerate(self.widths):
            for s in range(w):
                p=np.frombuffer(self.payload[pos:pos+stride],dtype=np.uint8).reshape(n,-1);pos+=stride
                out[:,i,:]|=np.unpackbits(p,axis=-1,count=self.group,bitorder="little").astype(np.uint16)<<s
        if pos!=len(self.payload) or out.max()>self.denominator:raise ValueError("invalid native rate count payload")
        a=torch.from_numpy(out.astype(np.float32).reshape(n,d))/self.denominator
        if sha256(a.contiguous().numpy().tobytes()).hexdigest()!=source_sha256:raise ValueError("rate reconstruction digest mismatch")
        return a
    def report(self):
        return dict(original_bytes=self.shape[0]*self.shape[1]*4,packed_payload_bytes=len(self.payload)+len(self.widths)+16,source_digest_bytes=32,archive_digest_bytes=32,group_bit_widths=list(self.widths))
