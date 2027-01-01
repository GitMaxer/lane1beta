"""Independent actual repair ticket memory, including retained parity and source."""
from pathlib import Path
from time import perf_counter
import gc,json,sys,tracemalloc
from ..hkb.bound_world import report
from ..hkb.compact_hybrid import CompactPage,RAW
from ..purple_hkb_delta_issuance_jan01.issuance import Write
from ..purple_compact_sole_jan01.carrier import CodecPolicy,CompactM
from ..purple_compact_sole_jan01.heap_probe import retained,proc
from ..purple_compact_walsh_jan01.benchmark import make
from .gate import RepairGate
from .benchmark import mutated

def run(method,regime):
    n=48;seed=22991 if regime=='dense'else 22993;b,s,p,_=make(seed,n,regime);g=RepairGate(b,CodecPolicy(('sense',),seed,'compact','context',n*4096+65536,1<<20,128<<10),1<<30);index=max(range(len(g.issued.pages)),key=lambda i:g.issued.pages[i].width)
    if method=='structured':
        old=g.issued;w='datum-0000';d=g.commit(g.prepare(old,(Write(report('obs-spare','red','spare',s[w],place=p[w]),None),)));pages=list(old.pages);q=pages[index];pages[index]=CompactPage.capture(b,q.slots,q.width,q.seed,q.geo,policy=RAW);assert pages[index]is not None;g.issue(CompactM.assemble(b,g.policy,d.epoch,tuple(pages)),d);del old,pages,q,d
    gc.collect();tracemalloc.start();base=proc()|dict(heap=retained(g),allocation=g.allocation());t=g.enroll_repair(index,method=method,extra_cap=1800 if method=='structured'else 800);gc.collect();protected=proc()|dict(heap=retained(g),allocation=g.allocation());gc.collect();tracemalloc.reset_peak();p=g.issued.pages[index]
    if method=='structured':missing=tuple(range(t.header.prefix,min(len(p.payload),t.header.prefix+t.header.block_words*t.header.word)))
    else:missing=tuple(range(min(24,len(p.payload))))
    object.__setattr__(p,'payload',mutated(p.payload,missing));start=perf_counter();r=g.repair_page(t,missing,allow_semantic=method=='structured');elapsed=(perf_counter()-start)*1e3;del p,t;gc.collect();after=proc()|dict(heap=retained(g),allocation=g.allocation(),status=r['status']);assert after['heap']['compact_m']==1 and after['heap']['raw_m']==after['heap']['raw_pages']==0;tracemalloc.stop();out=dict(method=method,regime=regime,seed=seed,base=base,protected=protected,after=after,elapsed_ms=elapsed,result=r);Path(__file__).with_name(f'memory_{regime}_{method}.json').write_text(json.dumps(out,indent=2)+'\n');print(method,regime,r['status'],elapsed,protected['heap']['model_bytes'],after['heap']['model_bytes'],after['trace_peak'],flush=True)
if __name__=='__main__':run(*sys.argv[1:])
