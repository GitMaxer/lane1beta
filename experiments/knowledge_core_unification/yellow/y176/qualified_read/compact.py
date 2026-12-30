"""Read-only immutable V2 snapshot-backed bank. No native authority grant."""
import threading,struct
import numpy as np
from .snapshot import HEADER,RECORD,MAGIC2,MODES_BY_ID,restore
from .codec import Binding,D
from .bank import req,task,ZERO

class CompactBank:
 """Validate once, keep only immutable bytes/index. External FactPermit mandatory."""
 def __init__(self,data,expected_snapshot_sha,owner,revision,epochs,expected_bindings):
  req(type(data)is bytes and data.startswith(MAGIC2),"compact store requires canonical immutable V2 bytes")
  checked=restore(data,expected_snapshot_sha,owner,revision,epochs,expected_bindings)
  self._payload=checked.payload_bytes;checked.close();del checked
  magic,count,ne,rev,size=HEADER.unpack_from(data);off=HEADER.size+8*ne;end=off+size
  rows=np.empty(count,np.uint32);offsets=np.empty(count,np.uint32)
  for i in range(count):
   rows[i]=RECORD.unpack_from(data,off)[0];offsets[i]=off
   row,ns,mid,exact,scale,error,npay=RECORD.unpack_from(data,off)
   off+=RECORD.size+ns+96+npay
  req(off==end,"validated compact directory mismatch")
  # Bytes-backed arrays are not writeable, unlike OWNDATA arrays with
  # merely setflags(write=False). Do not expose mutable input buffers.
  self._rows=np.frombuffer(rows.tobytes(),np.uint32)
  self._offsets=np.frombuffer(offsets.tobytes(),np.uint32)
  self._data=data;self._sha=expected_snapshot_sha;self._owner=owner;self._revision=revision;self._epochs=epochs;self._thread=threading.current_thread();self._task=task();self._closed=False
 @property
 def payload_bytes(self):return self._payload
 @property
 def byte_storage(self):return len(self._data)+self._rows.nbytes+self._offsets.nbytes
 def _local(self):
  return not self._closed and threading.current_thread()is self._thread and task()is self._task
 def _scope(self,owner,revision,epochs):
  return self._local()and owner is self._owner and revision==self._revision and epochs==self._epochs
 def lookup(self,owner,revision,epochs,binding):
  if not self._scope(owner,revision,epochs)or type(binding)is not Binding:return None
  binding.validate();i=int(np.searchsorted(self._rows,binding.row))
  if i>=len(self._rows)or self._rows[i]!=binding.row:return None
  base=int(self._offsets[i]);row,ns,mid,exact,scale,error,npay=RECORD.unpack_from(self._data,base)
  off=base+RECORD.size
  if self._data[off:off+ns]!=binding.source.encode("utf-8",errors="strict"):return None
  off+=ns
  if self._data[off:off+32]!=bytes.fromhex(binding.source_digest)or self._data[off+32:off+64]!=bytes.fromhex(binding.fact_digest):return None
  off+=96;mode=MODES_BY_ID[mid]
  if mode=="zero":v=np.frombuffer(ZERO,np.float32)
  elif mode=="signed_zero":v=(np.unpackbits(np.frombuffer(self._data,np.uint8,count=npay,offset=off))[:D].astype(np.uint32)<<31).view(np.float32)
  elif mode=="fp32":v=np.frombuffer(self._data,np.float32,count=D,offset=off)
  elif mode=="fp16":v=np.frombuffer(self._data,np.float16,count=D,offset=off).astype(np.float32)
  elif mode=="int8":v=(np.frombuffer(self._data,np.int8,count=D,offset=off).astype(np.float32)*np.float32(scale)).astype(np.float32)
  else:
   x=np.frombuffer(self._data,np.uint8,count=npay,offset=off);c=np.empty(D,np.uint8);c[0::2]=x&15;c[1::2]=x>>4
   v=((c.astype(np.int8)-7).astype(np.float32)*np.float32(scale)).astype(np.float32)
  v.setflags(write=False)
  return v,error,bool(exact)
 def snapshot_bytes(self,owner,revision,epochs):
  req(self._scope(owner,revision,epochs),"stale or foreign compact snapshot scope")
  return self._data,self._sha
 def close(self):
  req(self._local(),"foreign or expired compact bank")
  self._closed=True;self._data=b"";self._payload=0;self._rows=self._offsets=np.frombuffer(b"",np.uint32);self._owner=None
