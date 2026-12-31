"""P371: actual source CSR vs exact scalar and HMT compressed ranking/bounds.
Queries are disjoint real BPE IDs, not semantic targets. Fixed total source
address overlap is the authority; all times are read-stage CPU only.
"""
import argparse,json,random,hashlib,time
from dataclasses import asdict
from pathlib import Path
import numpy as np
from .birth import RUNTIMES,ASSETS
from .source_index import SourceIndex
from .sealed_geometry import Session,pin
from ziwago.core import harmonic_microzones as h
from ziwago.core import adaptive_harmonic_morphogenesis as a
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ziwago.organism.trainer_handoff import data_sha256
from .source_morph import WORDS
SEEDS=(12479,12487)
def main():
 import torch,ziwago
 from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--root',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);p.add_argument('--out',type=Path,required=True);q=p.parse_args()
 assert runtime_package_sha256(q.root)==RUNTIMES['hmt2'] and Path(ziwago.__file__).resolve().parents[1]==q.root.resolve()
 for f,s in ASSETS.items():assert hashlib.sha256((q.assets/'data/gpt2'/f).read_bytes()).hexdigest()==s
 seed=q.seed;random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.set_num_threads(1);rng=np.random.default_rng(seed)
 core=Flat(q.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(8,32),speech_representation='population',collect_telemetry=False)
 try:
  # Fixed disjoint query split, nested candidate sizes.
  ids=rng.choice(50256,size=16512,replace=False);query=ids[:128].tolist();candidates=ids[128:].tolist();assert len(set(query)&set(candidates))==0
  # Actual native codec uses a prepended space, so punctuation-bound word is
  # used to elicit a second real token ID when present. This tests orthographic
  # transport only, not a semantic role law.
  role=[]
  for word in WORDS:
   x=core.encode_text(word);y=[i for i in core.encode_text('('+word+')') if core.decode_token(i)==word]
   if len(x)==len(y)==1 and x!=y and not(set(x+y)&set(ids)):role.append((word,x[0],y[0]))
  role_ids=[i for _,x,y in role for i in (x,y)];
  for tid in query+candidates+role_ids:core.get_vec64(int(tid))
  state=lambda:data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
  pre=state();clock=int(core.chemistry.tick);rr=torch.random.get_rng_state().clone();start=time.perf_counter_ns();t=core.vsa_encoder.compile_harmonic_microzones(query+candidates,dtype=np.float64);compile_ns=time.perf_counter_ns()-start
  qt=h.NativeMicrozoneTable(tuple(query),t.bins[:128],t.coordinates[:128]);ct=h.NativeMicrozoneTable(tuple(candidates),t.bins[128:],t.coordinates[128:]);rt=core.vsa_encoder.compile_harmonic_microzones(role_ids,dtype=np.float64)
  assert state()==pre and torch.equal(rr,torch.random.get_rng_state()) and int(core.chemistry.tick)==clock
  output=[]
  for n in (2048,8192,16384):
   table=h.NativeMicrozoneTable(tuple(candidates[:n]),ct.bins[:n],ct.coordinates[:n]);st=time.perf_counter_ns();idx=SourceIndex.build(table);build_ns=time.perf_counter_ns()-st
   exact_time=[];csr_time=[];hmt_time=[];bounds_time=[];rows=[]
   for tid,b,c in zip(query,qt.bins,qt.coordinates):
    start=time.perf_counter_ns();exact=h.sparse_overlap(b,table.bins).sum(-1);ref=idx.rank(exact,10);exact_time.append(time.perf_counter_ns()-start)
    start=time.perf_counter_ns();score=idx.score(b);sel=idx.rank(score,10);csr_time.append(time.perf_counter_ns()-start);assert np.array_equal(score,exact) and np.array_equal(sel,ref)
    start=time.perf_counter_ns();approx=np.sum(table.coordinates*c[None],axis=(1,2));top=idx.rank(approx,10);hmt_time.append(time.perf_counter_ns()-start)
    start=time.perf_counter_ns();lo,hi=h.overlap_bounds(c,table.coordinates);lower=lo.sum(-1);upper=hi.sum(-1);assert np.all((lower<=exact)&(exact<=upper));floor=int(np.partition(lower,-10)[-10]);can=upper>=floor;bounds_time.append(time.perf_counter_ns()-start)
    assert all(can[j]for j in ref);rows.append(dict(token=tid,exact_max=int(exact[ref[0]]),top1_match=bool(top[0]==ref[0]),top10_intersection=len(set(top)&set(ref)),bound_candidates=int(can.sum()),bound_floor=floor,exact_top_ids=idx.ids[ref].tolist(),hmt_top_ids=idx.ids[top].tolist()))
   output.append(dict(n=n,queries=len(rows),index_bytes=sum(x.nbytes for x in (idx.ids,idx.bins,idx.offsets,idx.rows)),canonical_bytes=table.bins.nbytes,hmt_bytes=table.coordinates.nbytes,build_ns=build_ns,timing_ns=dict(exact_median=int(np.median(exact_time)),csr_median=int(np.median(csr_time)),hmt_median=int(np.median(hmt_time)),bound_median=int(np.median(bounds_time))),rows=rows))
  # Actual source owner transaction, captures own canonical rows/chemistry.
  owner_id='p371-'+str(seed)+'-'+pre;chem=a.capture_native_chemistry(core.chemistry,range(8),owner_id=owner_id);tx=Session(core.vsa_encoder,core.chemistry,range(8),owner_id,a.initial_resonance(a.HarmonicGeometry.fixed(),chem));triples=tuple(tuple(tuple(map(int,ids[j:j+3]))for j in range(i*192,(i+1)*192,3))for i in range(3));ticket=tx.prepare(triples);new,receipt=tx.commit(ticket);assert tx.generation==1 and state()==pre
  role_shape=None
  if len(role)>=4:
   rb=rt.bins.reshape(-1,2,8,5);n=len(role)//2
   def panel(i,j,label):return a.RolePairEvidence(owner_id,(clock,)*(j-i),h.PairBatch(tuple(label+':'+x for x,_,_ in role[i:j]),rb[i:j,0],rb[i:j,1],np.ones((j-i,8),bool)))
   law=a.qualify_role_transport(panel(0,n,'fit'),panel(n,len(role),'held'));role_shape=asdict(law)
  result=dict(seed=seed,runtime=RUNTIMES['hmt2'],assets=ASSETS,compile_ns=compile_ns,read_only=True,physical_ticks=0,panels=output,role_pairs=role,role_law=role_shape,transaction=dict(selected=ticket.selected,changes=len(receipt.changes),source_pin=ticket.source_pin,geometry=new.geometry.identity,state_pin=pin(new)),role_type='orthographic punctuation/space, not semantic')
  q.out.write_text(json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+'\n')
 finally:core.close()
if __name__=='__main__':main()
