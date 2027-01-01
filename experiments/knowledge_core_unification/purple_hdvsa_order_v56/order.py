"""Experimental ordered source witness; native encoder read only; no runtime installation."""
from dataclasses import dataclass
import hashlib,struct
import torch

D=2048
def req(ok,msg):
    if not ok: raise ValueError(msg)
def check(ids,enc):
    ids=tuple(ids)
    req(0<len(ids)<=32 and all(type(i) is int and 0<=i<enc.vocab_size for i in ids),'invalid/unsupported span')
    return ids

def sig(ids,ordered=True):
    ids=tuple(ids)
    if not ordered:ids=tuple(sorted(ids))
    # Length-framed uint32 legal BPE IDs, source span bounded by caller.
    return hashlib.sha256(struct.pack('<I',len(ids))+b''.join(struct.pack('<I',i) for i in ids)).hexdigest()

def encode(enc,ids,kind='union',start=0):
    ids=check(ids,enc)
    req(kind in ('union','relative','absolute'),'unknown mode')
    req(type(start) is int and start>=0 and start<=224,'bounded offset')
    tokens=[]
    for i,tid in enumerate(ids):
        x=enc.encode_token_id(tid).detach().float().reshape(8,256)
        req(bool(((x==0)|(x==1)).all()),'expected binary source SDR')
        if kind!='union':
            # 17 is coprime to 256, one slot-relative cyclic permutation per token.
            # Absolute is an equally sized positional control.
            p=i+(start if kind=='absolute' else 0)
            x=torch.roll(x,17*p,dims=1)
        tokens.append(x.reshape(D))
    return torch.stack(tokens).amax(dim=0)
def vector_sha(x):
    return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()

@dataclass(frozen=True)
class Grant:
    owner:str
    epoch:int
    role:str
    source:str
    ordered_span:str

class WitnessRegistry:
    """Reference exact source addressing; trusted grant from outside, not authentication.
    Holds union for original anchor unchanged, plus 32-byte ordered digest per slot.
    Different source signatures at the same anchor never overwrite each other in this reference.
    """
    def __init__(self,owner,enc):
        req(type(owner) is str and bool(owner),'owner')
        self.owner=owner;self.enc=enc;self.epoch=0;self._records={}
    def snapshot(self):
        return self.epoch,tuple(sorted((k,vector_sha(v)) for k,v in self._records.items()))
    def fixture_grant(self,role,source_ids,span):
        # Fixture only. No semantic authority inferred by hash.
        return Grant(self.owner,self.epoch,role,sig(check(source_ids,self.enc)),sig(check(span,self.enc)))
    def register(self,grant,role,source_ids,span):
        source=check(source_ids,self.enc);span=check(span,self.enc)
        req(type(grant) is Grant and grant.owner==self.owner and grant.epoch==self.epoch,'current owner epoch')
        req(role in ('AGENT','ACTION','RECIPIENT','OBJECT') and grant.role==role,'role')
        req(grant.source==sig(source) and grant.ordered_span==sig(span),'source digest')
        req(any(source[i:i+len(span)]==span for i in range(len(source)-len(span)+1)),'span absent from raw source')
        key=(role,grant.ordered_span)
        code=encode(self.enc,span)
        # Repeated identical span of the same role exists; don't mutate anchor.
        if key in self._records:
            req(torch.equal(code,self._records[key]),'encoder drift')
            self.epoch+=1
            return 'repeat'
        kind='distinct_alias' if any(k[0]==role and torch.equal(v,code) for k,v in self._records.items()) else 'new'
        self._records[key]=code.clone();self.epoch+=1
        return kind
