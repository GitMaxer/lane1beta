"""P2 fresh single-model subprocess memory controls; explicit RSS not energy."""
import argparse,gc,json,resource
from pathlib import Path
import psutil
from benchmark_cache import (dataset,v1,workload,bare_pass,recsha,allocation_audit)
from benchmark_p2 import fit
def mem():
    gc.collect()
    p=psutil.Process()
    return dict(rss_bytes=p.memory_info().rss,peak_process_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
def run(mode):
    checkpoints={'before_data':mem()}
    rows=dataset.build(5801,'local',v1);checkpoints['after_data']=mem()
    samples,requests,changed,single=workload(rows,5801,128)
    m,f=fit(rows,5801,mode);checkpoints['after_fit']=mem()
    first=bare_pass(m,requests);first_sha=recsha(first)
    del first;checkpoints['after_cold']=mem()
    second=bare_pass(m,requests);second_sha=recsha(second);assert first_sha==second_sha
    del second;checkpoints['after_warm']=mem()
    third=bare_pass(m,changed);third_sha=recsha(third)
    del third;checkpoints['after_changed']=mem()
    allocation=allocation_audit(m)if mode=='baseline'else m.allocation_audit()
    if hasattr(m,'clear_cache'):m.clear_cache()
    checkpoints['after_cache_clear']=mem()
    return dict(seed=5801,family='local',mode=mode,source_count=len(samples),requests=len(requests),
                receipt_sha=first_sha,changed_sha=third_sha,model_sha=f['summary']['model_sha'],
                memory=checkpoints,allocation=allocation)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=('packed_typed','packed_full','packed_second_hit'),required=True);p.add_argument('--out',required=True,type=Path);a=p.parse_args()
    a.out.write_text(json.dumps(run(a.mode),indent=2,allow_nan=False))
