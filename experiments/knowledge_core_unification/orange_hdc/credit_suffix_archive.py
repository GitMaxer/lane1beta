"""Externally pinned exact B1/B3 credit suffix; initial receiver is actual A W."""
from dataclasses import replace
import hashlib,struct
from pathlib import Path
from native_flat_scope import require
from native_credit_ledger import Ledger,Lesson,Record,RECORD,LHEAD,F,MAX_BYTES,sha,digest,validate_record
MAGIC=b'ORHDC211';HEAD=struct.Struct('<8sHHHH32s32s32s32s32s32s')
def encode(full,full_sha):
    A=[x for x in full.lessons if x.phase==0];B1=[x for x in full.lessons if x.phase==1];B3=[x for x in full.lessons if x.phase==2]
    require(A and B1 and B3 and len(full.lessons)<=2048,'exact original complete phased ledger')
    out=bytearray(HEAD.pack(MAGIC,1,len(A),len(B1),len(B3),sha(full_sha),sha(full.source_sha),sha(full.initial_sha),sha(full.A_sha),sha(full.B1_sha),sha(full.B3_sha)))
    for i,x in enumerate(B1+B3,len(A)):
      require(x.ordinal==i and x.W_sha is not None and len(x.rows)<=16,'exact original B source ordinal and W pin');out.extend(LHEAD.pack(i,len(x.rows),sha(x.sid_sha),sha(x.W_sha)))
      for r in x.rows:
        validate_record(r);out.extend(RECORD.pack(r.target,r.budget,r.dose,r.alpha,int(r.rejected),0,r.changed,sha(r.feature_sha),sha(r.pre),sha(r.post)));out.extend(r.feature)
    return bytes(out)
def decode(raw,expected_sha,*,full_sha,source_sha,initial_sha,A_sha,B1_sha,B3_sha):
    require(type(raw)is bytes and 0<len(raw)<=MAX_BYTES and digest(raw)==expected_sha and len(raw)>=HEAD.size,'external exact B credit suffix commitment')
    magic,version,na,nb,nc,full,src,init,a,b,c=HEAD.unpack_from(raw)
    require(magic==MAGIC and version==1 and na>0 and nb>0 and nc>0 and na+nb+nc<=2048 and (full.hex(),src.hex(),init.hex(),a.hex(),b.hex(),c.hex())==(full_sha,source_sha,initial_sha,A_sha,B1_sha,B3_sha),'exact external source/ledger and phase suffix lineage')
    pos=HEAD.size;ls=[]
    for i in range(na,na+nb+nc):
      require(pos+LHEAD.size<=len(raw),'complete canonical suffix lesson');index,n,sid,w=LHEAD.unpack_from(raw,pos);pos+=LHEAD.size
      require(index==i and n<=16 and w!=bytes(32),'exact original suffix lesson ordinal/W');rr=[]
      for _ in range(n):
        require(pos+RECORD.size+F<=len(raw),'complete suffix credit record');t,budget,dose,alpha,reject,reserved,changed,fs,pre,post=RECORD.unpack_from(raw,pos);pos+=RECORD.size
        require(reserved==0 and reject in(0,1),'canonical suffix flags');f=raw[pos:pos+F];pos+=F
        r=Record(t,budget,dose,alpha,bool(reject),changed,fs.hex(),pre.hex(),post.hex(),f);validate_record(r);rr.append(r)
      ls.append(Lesson(1 if i<na+nb else 2,i,sid.hex(),w.hex(),tuple(rr)))
    require(pos==len(raw),'no trailing B credit suffix')
    # Archive receiver is the exact current historical A W, not original initial W; no A receipts invented.
    return Ledger(source_sha,full_sha,A_sha,A_sha,B1_sha,B3_sha,tuple(ls))

def load(path,expected_sha,**pins):
    p=Path(path);require(p.is_file()and 0<p.stat().st_size<=MAX_BYTES,'bounded exact credit suffix file')
    with p.open('rb')as f:raw=f.read(MAX_BYTES+1)
    return decode(raw,expected_sha,**pins)
