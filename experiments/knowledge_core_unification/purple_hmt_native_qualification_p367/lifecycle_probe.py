"""P378: prospective source lifecycle policy with held, bursty read workload.
Budget 768 calibrated from P376; two new owners, exact actual BPE addresses.
Measure full update+query lifecycle, not only component microbenchmarks.
"""
import argparse,json,random,time,hashlib
from pathlib import Path
import numpy as np
from .birth import ASSETS
from .hmt3_live import RUNTIME
from .versioned_source_index import create,append_coalesced,LifecycleIndex,fast_rank
from .source_index import SourceIndex
from ziwago.core import harmonic_microzones as h
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ziwago.organism.trainer_handoff import data_sha256
SEEDS=(12523,12529)
WORKLOAD=(16,16,128,1024,1024,1024,16,16,1,128,1024,1024,16,16,1024,16)
def main():
 import torch,ziwago
 from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--root',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);p.add_argument('--out',type=Path,required=True);q=p.parse_args();assert runtime_package_sha256(q.root)==RUNTIME and Path(ziwago.__file__).resolve().parents[1]==q.root.resolve()
 for f,s in ASSETS.items():assert hashlib.sha256((q.assets/'data/gpt2'/f).read_bytes()).hexdigest()==s
 seed=q.seed;random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.set_num_threads(1);rng=np.random.default_rng(seed)
 core=Flat(q.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(8,32),speech_representation='population',collect_telemetry=False)
 try:
  ids=rng.choice(50256,size=16384+512+128,replace=False).tolist();[core.get_vec64(int(i))for i in ids];state=lambda:data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}));pin=state();clock=int(core.chemistry.tick);rng0=torch.random.get_rng_state().clone();table=core.vsa_encoder.compile_harmonic_microzones(ids,dtype=np.float64);assert state()==pin and torch.equal(rng0,torch.random.get_rng_state()) and int(core.chemistry.tick)==clock
  def part(i,j):return h.NativeMicrozoneTable(tuple(ids[i:j]),table.bins[i:j],table.coordinates[i:j])
  owner='p378:'+str(seed)+':'+pin;s=create(owner,0,part(0,16384));live=LifecycleIndex(s,read_budget=768);rows=[];qbank=table.bins[-128:]
  for wave,count in enumerate(WORKLOAD):
   i=16384+wave*32;j=i+32;seq=rng.integers(0,len(qbank),size=count);timings={};digests={}
   # Rotate arm order: same content, unchanged source, matched read traces.
   modes=('full','overlay','adaptive');order=modes[wave%3:]+modes[:wave%3]
   for mode in order:
    begin=time.perf_counter_ns()
    if mode=='full':idx=SourceIndex.build(part(0,j));reader=idx.score
    elif mode=='overlay':s=append_coalesced(s,part(i,j),owner=owner,epoch=0,expected_generation=wave);reader=s.score
    else:live.append(part(i,j),owner=owner,epoch=0,expected_generation=wave);reader=live.score
    build=time.perf_counter_ns()-begin;start=time.perf_counter_ns();d=hashlib.sha256();idarr=np.asarray(ids[:j],dtype=np.int64)
    for qi in seq:
     scores=reader(qbank[qi]);rank=fast_rank(idarr,scores,10);d.update(scores.tobytes());d.update(idarr[rank].tobytes())
    elapsed=time.perf_counter_ns()-start;timings[mode]=dict(update_ns=build,query_ns=elapsed,total_ns=build+elapsed);digests[mode]=d.hexdigest()
   assert len(set(digests.values()))==1 and live.snapshot.pin==s.pin;rows.append(dict(wave=wave+1,source_rows=j,queries=count,source_pin=s.pin,adaptive_parts=len(live.snapshot.parts),compactions=live.compactions,timings=timings,exact_query_digest=digests['full']))
  assert state()==pin and int(core.chemistry.tick)==clock
  q.out.write_text(json.dumps(dict(seed=seed,runtime=RUNTIME,assets=ASSETS,physical_ticks=0,read_budget=768,rows=rows,native_unchanged=True,complete=True),sort_keys=True,indent=2)+'\n')
 finally:core.close()
if __name__=='__main__':main()
