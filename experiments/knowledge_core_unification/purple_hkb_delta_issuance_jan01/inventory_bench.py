"""Cost of standalone consistency check (not the same scope as factual scan)."""
import json,time,statistics
from .inventory import validate_atlas_inventory
from ..hkb.bound_world import world
from ..hkb.superposition import Memory
from ..purple_hkb_complete_issuance_jan01.complete import CompleteSeal,_source_inventory

def run(seed,n,width):
    w=world(seed,n)
    m=Memory.acquire(w.body,("sense",),width=width,seed=seed)
    helper=[];baseline_scan=[];full_issue=[]
    for _ in range(3):
        start=time.perf_counter();report=validate_atlas_inventory(w.body);helper.append((time.perf_counter()-start)*1000)
        start=time.perf_counter();inventory=_source_inventory(w.body,("sense",));baseline_scan.append((time.perf_counter()-start)*1000)
        start=time.perf_counter();issue=CompleteSeal.issue(m,w.body);full_issue.append((time.perf_counter()-start)*1000)
        assert len(inventory)==issue.count==n
    return dict(seed=seed,n=n,width=width,**report.metrics,helper_ms=helper,baseline_factual_scan_ms=baseline_scan,
                full_issue_ms=full_issue,helper_median_ms=statistics.median(helper))
if __name__=="__main__":
    print(json.dumps([run(s,n,w) for s,n,w in ((268601,48,256),(268603,192,256),(268605,512,256),
                                               (268607,48,512),(268609,192,512),(268611,512,512))],indent=2))
