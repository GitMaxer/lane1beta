"""Equivalent private native projector columns; one guarded reusable scratch."""
from contextlib import contextmanager
import hashlib,struct
import torch
from native_flat_scope import require,t_sha
from native_synaptic_bank import ExactSynapticBank

def reconstructed_sha(base,cols,values,rows=8):
    require(base.device.type=='cpu'and base.dtype==torch.float32 and base.is_contiguous()
            and cols.dtype==torch.int64 and values.dtype==base.dtype
            and values.shape==(base.shape[0],len(cols)),'exact CPU FP32 streamed reconstruction')
    inner=hashlib.sha256()
    for start in range(0,base.shape[0],rows):
        block=base[start:start+rows].detach().clone()
        block[:,cols]=values[start:start+len(block)]
        inner.update(memoryview(block.view(torch.uint8).numpy()))
    raw=str((str(base.dtype),tuple(base.shape))).encode('ascii')+b'\0'+inner.digest()
    outer=hashlib.sha256(b"ziwago.trainer-handoff.data.v1\0");outer.update(b't');outer.update(struct.pack('>Q',len(raw)));outer.update(raw)
    return outer.hexdigest()

class CachedExactSynapticBank(ExactSynapticBank):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        require(self.base.device.type=='cpu','bounded CPU scratch profile')
        self._work=None;self._cached=None;self.reuse_count=0;self.switch_count=0
    def _restore(self,key):
        if self._work is None:
            self._work=super()._restore(key);return self._work
        require(self._cached is not None,'cached scratch lacks exact receipt')
        old_key,old_cols,old_pin=self._cached
        require(t_sha(self._work)==old_pin,'cached working projector changed')
        rec=self.banks.get(key)
        expected=self.base_sha if rec is None else rec[2][2]
        if rec is not None:
            require(t_sha(rec[0])==rec[2][0]and t_sha(rec[1])==rec[2][1],'exact current private bank receipt')
        if old_key==key and old_pin==expected:
            self.reuse_count+=1;return self._work
        self._work[:,old_cols]=self.base[:,old_cols]
        require(t_sha(self._work)==self.base_sha,'exact cached scratch base after prior columns reset')
        if rec is not None:self._work[:,rec[0]]=rec[1]
        require(t_sha(self._work)==expected,'exact cached new private projector')
        self.switch_count+=1;return self._work
    def _extract(self,work):
        require(work is self._work and work.dtype==torch.float32 and work.shape==self.base.shape and work.is_contiguous(),'exact cached native scratch')
        changed=torch.zeros(work.shape[1],dtype=torch.bool)
        for start in range(0,work.shape[0],8):
            w=work[start:start+8];b=self.base[start:start+8]
            require(bool(torch.isfinite(w).all()),'actual native finite projector')
            changed|=(w.view(torch.int32)!=b.view(torch.int32)).any(dim=0)
        cols=torch.where(changed)[0].contiguous()
        require(len(cols)<=self.capacity,'explicit local native column capacity')
        values=work[:,cols].detach().contiguous().clone()
        pin=(t_sha(cols),t_sha(values),t_sha(work))
        require(reconstructed_sha(self.base,cols,values)==pin[2],'exact streamed reconstruction')
        return cols,values,pin
    @contextmanager
    def scope(self,key,permit,supplier,*,writing=False):
        try:
            with super().scope(key,permit,supplier,writing=writing)as w:yield w
            r=self.banks.get(key)
            cols=torch.empty(0,dtype=torch.int64)if r is None else r[0].detach().clone()
            pin=self.base_sha if r is None else r[2][2]
            require(t_sha(self._work)==pin,'cached private projector commit exact')
            self._cached=(key,cols,pin)
        except BaseException:
            self._work=None;self._cached=None;raise
    def close(self):
        super().close();self._work=None;self._cached=None
