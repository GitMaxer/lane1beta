"""CPU isolated dense block connector throughput and exact state controls."""
import argparse,json,statistics,time,sys
from pathlib import Path
sys.path[:0]=[str(Path(__file__).resolve().parents[2]),str(Path(__file__).resolve().parents[2]/'tests')]
import torch
from test_nightlab_11_connector_dense import Reference,owner_pair
from ziwago.cortex.moe_cortex import export_runtime_tree
from ziwago.organism.trainer_handoff import data_sha256

def study(quick=False):
    out=[]
    for n,k in [(512,12),(1024,24)]:
        for batch in (1,8):
            a,b=owner_pair(n,n,32,k,torch.float32,'ordinary')
            g=torch.Generator().manual_seed(7);x=torch.randn(batch,n,generator=g)
            expected=Reference.forward(b,x);actual=a.forward(x)
            assert torch.equal(actual.view(torch.uint8),expected.view(torch.uint8))
            assert data_sha256(export_runtime_tree(a))==data_sha256(export_runtime_tree(b))
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:a.forward(x)
            opnames={k.key for k in prof.key_averages()};assert 'aten::scatter_add_' in opnames and 'aten::index_put_' not in opnames
            methods=(lambda:Reference.forward(b,x),lambda:a.forward(x));ns=[[],[]];cpu=[[],[]]
            for run in methods:
                for _ in range(3):run()
            loops=3 if quick else 12;reps=6 if quick else 10
            for i in range(reps):
                for m in ((0,1) if i%2==0 else (1,0)):
                    st=time.perf_counter_ns();cp=time.process_time_ns()
                    for _ in range(loops):methods[m]()
                    cpu[m].append((time.process_time_ns()-cp)/loops)
                    ns[m].append((time.perf_counter_ns()-st)/loops)
            med=[statistics.median(v) for v in ns];cm=[statistics.median(v) for v in cpu]
            # Both giant int64 coordinate vectors are avoided. Expanded
            # scatter index is a view, not a promise of allocator peak.
            out.append(dict(n=n,k=k,batch=batch,old_ns=ns[0],new_ns=ns[1],median_old_ns=med[0],median_new_ns=med[1],speedup=med[0]/med[1],cpu_old_ns=cpu[0],cpu_new_ns=cpu[1],cpu_median_old_ns=cm[0],cpu_median_new_ns=cm[1],cpu_speedup=cm[0]/cm[1],flattened_index_materialized_bytes=2*a.block_weights.numel()*8,output_sha=data_sha256(actual),state_sha=data_sha256(export_runtime_tree(a)),scatter_used=True))
    return out
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--quick',action='store_true');p.add_argument('--threads',type=int,default=1);p.add_argument('--output',required=True);a=p.parse_args();torch.set_num_threads(a.threads)
    Path(a.output).write_text(json.dumps({'torch':torch.__version__,'threads':a.threads,'rows':study(a.quick),'gpu_claim':False,'full_organism_claim':False},indent=2,sort_keys=True)+'\n')
