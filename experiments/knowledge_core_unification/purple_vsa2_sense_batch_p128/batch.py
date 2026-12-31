"""Ephemeral one-owner page reconstruction, no cross-batch field cache."""
from time import perf_counter
from ..hkb.superposition import Memory,values
from ..purple_vsa2_pageplan_p105.pageplan import PagePlan
from ..purple_vsa2_sense_hkb_query_p127.bridge import Reader

class BatchMemory:
    def __init__(self,memory,mode):
        if type(memory) is not Memory or mode not in ("bulk_svd","pageplan"):
            raise ValueError("current typed Memory and supported batch plan")
        if not memory.current() or not memory.content_current():raise ValueError("stale memory")
        self.memory=memory
        self.owner=memory.owner
        self.predicates=memory.predicates
        self.mode=mode
        self.active=True
        self._decoded={}
        self._slots={s.key:i for i,p in enumerate(memory.pages) for s in p.slots}
        self.calls=0;self.misses=0;self.reconstructed=0;self.time=0.;self.plan_bytes=0;self.field_bytes=0
    def recover(self,key):
        if not self.active:return "stale_batch",None
        m=self.memory
        if not m.current():return "stale",None
        if not m.content_current():return "interference",None
        self.calls+=1
        i=self._slots.get(key)
        if i is None:self.misses+=1;return "missing",None
        if i not in self._decoded:
            t=perf_counter();page=m.pages[i]
            if self.mode=="bulk_svd":
                result=page.unbind(m.seed);status="recovered" if result is not None else "interference"
            else:
                plan=PagePlan.compile(m,key);self.plan_bytes+=plan.nbytes()
                status,result=plan.recover_all(m,key,solver="scipy")
            self.time+=perf_counter()-t;self.reconstructed+=1
            if status!="recovered" or result is None:return status,None
            self.field_bytes+=sum(values(f).nbytes for f in result.values())
            self._decoded[i]=result
        if not m.current():return "stale",None
        return "recovered",self._decoded[i][key]
    def close(self):
        self._decoded.clear();self.active=False
    def metrics(self):
        return dict(calls=self.calls,misses=self.misses,reconstructed=self.reconstructed,
                    reconstruction_s=self.time,plan_bytes=self.plan_bytes,ephemeral_field_bytes=self.field_bytes)

class Batch:
    def __init__(self,reader,mode):
        if type(reader) is not Reader:raise ValueError("qualified source reader")
        self.a=BatchMemory(reader.m256,mode);self.b=BatchMemory(reader.m512,mode)
        self.reader=Reader(reader.owner_sha,self.a,self.b)
    def __enter__(self):return self.reader
    def __exit__(self,exc_type,exc,tb):
        self.a.close();self.b.close()
    def metrics(self):return {"256":self.a.metrics(),"512":self.b.metrics()}
