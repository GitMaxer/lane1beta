"""P376 real HMT3 token address growth; matched exact source baseline.
No runtime write: actual encoder source rows are copied into detached index.
"""
import argparse,json,random,time,hashlib
from pathlib import Path
import numpy as np
from .birth import ASSETS
from .hmt3_live import RUNTIME
from .versioned_source_index import create,append,append_coalesced,fast_rank
from .source_index import SourceIndex
from ziwago.core import harmonic_microzones as h
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ziwago.organism.trainer_handoff import data_sha256
SEEDS=(12511,12517)
def main():
 import torch,ziwago
 from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--root',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);p.add_argument('--out',type=Path,required=True);q=p.parse_args();assert runtime_package_sha256(q.root)==RUNTIME and Path(ziwago.__file__).resolve().parents[1]==q.root.resolve()
 for f,s in ASSETS.items():assert hashlib.sha256((q.assets/'data/gpt2'/f).read_bytes()).hexdigest()==s
 seed=q.seed;random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.set_num_threads(1);rng=np.random.default_rng(seed)
 core=Flat(q.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(8,32),speech_representation='population',collect_telemetry=False)
 try:
  ids=rng.choice(50256,size=16384+512+64,replace=False).tolist();[core.get_vec64(int(i))for i in ids];state=lambda:data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}));pin=state();clock=int(core.chemistry.tick);rng0=torch.random.get_rng_state().clone();table=core.vsa_encoder.compile_harmonic_microzones(ids,dtype=np.float64)
  assert state()==pin and torch.equal(rng0,torch.random.get_rng_state()) and int(core.chemistry.tick)==clock
  def part(i,j):return h.NativeMicrozoneTable(tuple(ids[i:j]),table.bins[i:j],table.coordinates[i:j])
  owner='p376:'+str(seed)+':'+pin;s=create(owner,0,part(0,16384));coalesced=s;original=s.pin;rows=[];queries=table.bins[-64:]
  # 16 actual append transactions. Rebuild and append from identical rows.
  for wave in range(16):
   i=16384+wave*32;j=i+32;begin=time.perf_counter_ns();s=append(s,part(i,j),owner=owner,epoch=0,expected_generation=wave);append_ns=time.perf_counter_ns()-begin
   begin=time.perf_counter_ns();coalesced=append_coalesced(coalesced,part(i,j),owner=owner,epoch=0,expected_generation=wave);overlay_ns=time.perf_counter_ns()-begin;assert coalesced.pin==s.pin
   begin=time.perf_counter_ns();ref=SourceIndex.build(part(0,j));rebuild_ns=time.perf_counter_ns()-begin
   tt=dict(append=[],overlay=[],rebuild=[],direct=[],rank_full=[],rank_fast=[]);queries_checked=0
   for b in queries:
    begin=time.perf_counter_ns();actual=s.score(b);tt['append'].append(time.perf_counter_ns()-begin)
    begin=time.perf_counter_ns();expected=ref.score(b);tt['rebuild'].append(time.perf_counter_ns()-begin)
    begin=time.perf_counter_ns();ov=coalesced.score(b);tt['overlay'].append(time.perf_counter_ns()-begin)
    begin=time.perf_counter_ns();rank=ref.rank(expected,10);tt['rank_full'].append(time.perf_counter_ns()-begin)
    begin=time.perf_counter_ns();quick=fast_rank(ref.ids,expected,10);tt['rank_fast'].append(time.perf_counter_ns()-begin);assert np.array_equal(rank,quick) and np.array_equal(ov,expected)
    # Strong prevalidated direct source baseline: no canonicalisation or sort
    # inside timed score; all methods return every exact score, not top-k only.
    begin=time.perf_counter_ns();direct=np.count_nonzero(b[None,:,:,None]==ref.bins[:,:,None,:],axis=(1,2,3));tt['direct'].append(time.perf_counter_ns()-begin)
    assert np.array_equal(actual,expected) and np.array_equal(direct,expected);queries_checked+=1
   rows.append(dict(wave=wave+1,n=j,parts=len(s.parts),overlay_parts=len(coalesced.parts),append_ns=append_ns,overlay_ns=overlay_ns,rebuild_ns=rebuild_ns,score_medians_ns={k:int(np.median(v))for k,v in tt.items() if v},queries=queries_checked,pin=s.pin))
  final=s;start=time.perf_counter_ns();compact=s.compact();compaction_ns=time.perf_counter_ns()-start;assert compact.pin==s.pin
  for b in queries:assert np.array_equal(compact.score(b),s.score(b)) and np.array_equal(compact.rank(b,10)[0],s.rank(b,10)[0])
  assert state()==pin and int(core.chemistry.tick)==clock
  q.out.write_text(json.dumps(dict(seed=seed,runtime=RUNTIME,assets=ASSETS,physical_ticks=0,rows=rows,initial_index_pin=original,final_index_pin=final.pin,initial_rows=16384,added_rows=512,compaction_ns=compaction_ns,compacted_parts=len(compact.parts),coalesced_parts=len(coalesced.parts),coalesced_exact_pin=coalesced.pin==final.pin,compaction_exact=True,all_source_rows=True,native_unchanged=True),sort_keys=True,indent=2)+'\n')
 finally:core.close()
if __name__=='__main__':main()
