import hashlib,struct
import numpy as np
import pytest
from qualified_read import Binding,Bank,build_record,freeze,CompactBank
from qualified_read.snapshot import HEADER,RECORD,digest
def test_last_record_malformed_no_publication():
 o=object();rev="4"*64;ep=(1,);bs=[Binding(i,"r"+str(i),"1"*64,"2"*64)for i in range(3)]
 bank=Bank(o,rev,ep,[build_record(b,np.zeros(516,np.float32),"int4")for b in bs]);data,h=freeze(bank,o,rev,ep,version=2)
 body=bytearray(data[:-32]);off=HEADER.size+8
 for i in range(2):
  row,ns,mid,exact,scale,error,npay=RECORD.unpack_from(body,off);off+=RECORD.size+ns+96+npay
 struct.pack_into("<I",body,off,1) # duplicate last row after two valid records
 corrupt=bytes(body)+hashlib.sha256(body).digest()
 with pytest.raises(ValueError):CompactBank(corrupt,digest(corrupt),o,rev,ep,bs)
 good=CompactBank(data,h,o,rev,ep,bs);assert good.lookup(o,rev,ep,bs[-1])is not None
 good.close();bank.close()
