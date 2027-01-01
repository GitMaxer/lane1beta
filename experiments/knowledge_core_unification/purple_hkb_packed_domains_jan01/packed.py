"""One shared immutable TT base; packed conditional records, transient decode.
No retained tuple of Edit objects, no duplicate base, no old Spec chain.
"""
from dataclasses import dataclass
import numpy as np
from ..hkb.contract import encode,require
from ..purple_hkb_patch_bank_jan01.bank import Bank,Edit,SHAPE,ALL
MAX_EDITS=12
@dataclass(frozen=True,slots=True)
class PackedBank:
    base:object
    records:bytes
    n:int
    base_receipt:bytes=b""
    proved:bool=True
    @classmethod
    def from_bank(cls,b,proved=True):
        require(type(b)is Bank and len(b.edits)<=MAX_EDITS and b.base.family=="tt","bounded TT bank")
        rows=[]
        for e in b.edits:
            require(len(e.levels)==len(SHAPE) and len(e.support) in (0,len(SHAPE)) and -2<=e.axis<len(SHAPE),"packed edit schema")
            require(not proved or len(e.receipt)==32,"proved edit receipt")
            rows.append(e.levels+bytes([e.axis+2,len(e.support)])+e.support+len(e.core).to_bytes(2,"little")+e.core+(e.receipt if proved else b""))
        require(not proved or len(b.base_receipt)==32,"proved base receipt")
        return cls(b.base,b"".join(rows),len(rows),b.base_receipt if proved else b"",proved)
    @property
    def family(self):return "packed-bank"
    @property
    def rank(self):return self.base.rank
    def bank(self):
        require(0<=self.n<=MAX_EDITS,"packed count")
        rows=[];i=0;b=self.records
        for _ in range(self.n):
            require(i+10<=len(b),"truncated packed edit")
            lv=b[i:i+6];axis=b[i+6]-2;ns=b[i+7];i+=8
            require(ns in (0,6)and -2<=axis<6 and all(0<v<(1<<n)for v,n in zip(lv,SHAPE)),"packed edit bounds")
            support=b[i:i+ns];i+=ns;size=int.from_bytes(b[i:i+2],"little");i+=2
            require(i+size+(32 if self.proved else 0)<=len(b),"truncated edit payload")
            core=b[i:i+size];i+=size;receipt=b[i:i+32]if self.proved else b"";i+=32 if self.proved else 0
            require(not support or all(v and not(v&~m)for v,m in zip(support,lv)),"unsupported mask")
            if axis==-1:require(not core,"scope cannot carry numeric payload")
            elif axis==-2:require(len(core)%10==0,"memo payload")
            else:
                shape=self.base.arrays()[axis].shape
                require(len(core)==8*shape[0]*shape[2]*int(lv[axis]).bit_count(),"wrong core slice size")
            rows.append(Edit(lv,axis,core,receipt,support))
        require(i==len(b),"unexpected packed trailing bytes")
        return Bank(self.base,tuple(rows),self.base_receipt)
    def packed(self):return encode(["packed-conditional.v1",self.n,self.proved,len(self.base.packed())])+self.base.packed()+self.base_receipt+self.records
    def predict(self,x):return self.bank().predict(x)
    def masks(self):return self.bank().masks()
    def certify(self,root):return PackedBank.from_bank(self.bank().certify(root))
    def check_receipts(self,root):return self.proved and self==self.certify(root)
