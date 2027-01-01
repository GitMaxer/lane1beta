"""Frozen held-scale benchmark using actual HKB recursive/flat source results."""
import json,time,statistics,tracemalloc,gc,sys
from pathlib import Path
from hashlib import sha256
import world
from recursive import Session
from proof_wire import *
DEV=(59003,59009);HELD=(59107,59113,59119,59123)
world.DEV=DEV;world.HELD=HELD
# Distinct worlds; two small/medium and two large independent width worlds.
SCALE={59003:4,59009:20,59107:4,59113:20,59119:64,59123:64}
def median(fn,repeats=3):
 values=[];result=None
 for _ in range(repeats):
  t=time.perf_counter_ns();result=fn();values.append(time.perf_counter_ns()-t)
 return statistics.median(values)/1e6,result
def trace(fn):
 gc.collect();tracemalloc.start();result=fn();_,peak=tracemalloc.get_traced_memory();tracemalloc.stop();return peak,result
def run(seed,example=False):
 n=SCALE[seed];b,s,req,truth,labels,pins,w,places,*_=world.create(seed,n=n);session=Session(b,s);rows=[]
 for count in sorted(set((1,min(12,len(req)),len(req)))):
  q=req[:count];t0=time.perf_counter_ns();r=session.query(q);queryms=(time.perf_counter_ns()-t0)/1e6;t0=time.perf_counter_ns();flat=session.query(q,strategy='flat');flatms=(time.perf_counter_ns()-t0)/1e6
  assert r.status=='complete' and r.semantic()==flat.semantic();assert len(r.outcomes)==count
  oldms,old=median(r.wire);assert flat.wire()==old
  oldparse_ms,_=median(lambda:parsed(old,Limits().expanded_bytes))
  encms,compact=median(lambda:encode_result(r,session));assert compact==encode_result(flat,session)
  decms,restored=median(lambda:unpack(compact));assert restored==old
  fullms,v=median(lambda:verify_live(compact,session,q),2);assert v.status=='verified_candidate_read' and v.canonical==old and not v.execution_permitted and not v.source_authority
  ep,_=trace(lambda:encode_result(r,session));dp,_=trace(lambda:unpack(compact));op,_=trace(r.wire);pp,_=trace(lambda:parsed(old,Limits().expanded_bytes))
  d=json.loads(compact);row=dict(seed=seed,width=w,roots=n,requests=count,correct=sum(t is not None and t==o.proposal for t,o in zip(truth[:count],r.outcomes)),false=sum(o.proposal is not None and t!=o.proposal for t,o in zip(truth[:count],r.outcomes)),old_bytes=len(old),compact_bytes=len(compact),saved=1-len(compact)/len(old),old_wire_ms=oldms,old_parse_ms=oldparse_ms,compact_encode_ms=encms,compact_decode_ms=decms,live_verify_ms=fullms,source_query_ms=queryms,flat_query_ms=flatms,old_wire_peak=op,old_parse_peak=pp,compact_encode_peak=ep,compact_decode_peak=dp,old_sha=sha256(old).hexdigest(),compact_sha=sha256(compact).hexdigest(),table_counts={k:len(v) for k,v in d['tables'].items()},outcomes=len(r.outcomes),probes=len(r.probes),edges=len(r.edges),prior_cues=len(json.loads(old)['cue_table']),all_parity=True)
  rows.append(row);print(seed,w,count,'bytes',len(old),len(compact),'encode/decode/verify ms',round(encms,2),round(decms,2),round(fullms,2),'PASS',flush=True)
  if example and count==1:
   Path('example.prior.json').write_bytes(old);Path('example.compact.json').write_bytes(compact)
 return rows
if __name__=='__main__':
 stage=sys.argv[1];seeds=DEV if stage=='dev' else HELD if stage=='held' else None;assert seeds is not None
 if stage=='held':
  for line in Path('CODE_SHA256').read_text().splitlines():h,f=line.split();assert sha256(Path(f).read_bytes()).hexdigest()==h
 rows=[]
 for seed in seeds:rows+=run(seed,example=(stage=='held' and seed==seeds[0]))
 Path(stage+'.json').write_text(json.dumps(rows,indent=2,sort_keys=True))
