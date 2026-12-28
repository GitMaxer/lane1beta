"""Synthetic exact retained-content comparison, not native runtime/RSS speed."""
import argparse,json,resource,time
from pathlib import Path
import torch
from tools.probes.immutable_resource_history import ImmutableResourceHistory,TensorField

def run():
    torch.set_num_threads(1);fields=(TensorField('u_syn',torch.float32,(32,32)),TensorField('eligibility',torch.float32,(32,32)),TensorField('mask',torch.bool,(32,32)))
    gen=torch.Generator().manual_seed(42);mask=torch.rand((32,32),generator=gen)>.4
    base=[torch.rand((32,32),generator=gen) for _ in range(8)]
    out=[]
    for mode in ('repeated','unique'):
        h=ImmutableResourceHistory(source_pin='4'*64,tick_period_ns=1_000_000,fields=fields,max_retained_bytes=8*1024*1024,max_frames=256)
        exact_reference={};start=time.monotonic()
        for i in range(128):
            value={'u_syn':(base[i%4] if mode=='repeated' else torch.rand((32,32),generator=gen)).clone(),
                   'eligibility':(base[4+i%4] if mode=='repeated' else torch.rand((32,32),generator=gen)).clone(), 'mask':mask.clone()}
            h.append(tick=2*i,source_pin=h.manifest.source_pin,geometry_sha256=h.manifest.geometry_sha256,values=value)
            exact_reference[2*i]={k:v.numpy().tobytes() for k,v in value.items()}
        q=h.budget();all_retrieval_exact=all(h.value(t,k).numpy().tobytes()==v for t,vs in exact_reference.items() for k,v in vs.items())
        assert all_retrieval_exact
        naive=sum(sum(map(len,v.values())) for v in exact_reference.values());record=dict(mode=mode,observations=128,fields=3,
            exact_reference_values=384,all_retrieval_exact=all_retrieval_exact,naive_payload_bytes=naive,retained_payload_bytes=q.payload_bytes,
            defined_logical_retained_bytes=q.retained_logical_bytes,unique_payloads=q.unique_payloads,frame_index_bytes=q.frame_index_bytes,
            blob_index_bytes=q.blob_index_bytes,geometry_header_bytes=q.header_bytes,scope='selected caller-provided synthetic CPU tensors, logical content only')
        h.discard_before(128);d=h.budget();record.update(after_explicit_prune_frames=d.frames,after_explicit_prune_payload_bytes=d.payload_bytes,
            after_explicit_prune_logical_bytes=d.retained_logical_bytes,all_survivors_exact=all(h.value(t,k).numpy().tobytes()==v for t,vs in exact_reference.items() if t>=128 for k,v in vs.items()),elapsed_seconds=time.monotonic()-start)
        out.append(record)
    return dict(seed=42,threads=1,rows=out,peak_process_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.write_text(json.dumps(run(),indent=2)+'\n')
if __name__=='__main__':main()
