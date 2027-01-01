"""Independent actual-source churn benchmark, exact full/flat/delta parity."""
import json,time,statistics,tracemalloc,gc,sys
from pathlib import Path
from hashlib import sha256
from churn import create,step,STAGES,DEV,HELD
from recursive import Session
from proof_wire import encode_result,unpack,verify_live
from proof_delta import *
def median(fn,repeats=3):
 values=[];result=None
 for _ in range(repeats):
  t=time.perf_counter_ns();result=fn();values.append(time.perf_counter_ns()-t)
 return statistics.median(values)/1e6,result
def trace(fn):
 gc.collect();tracemalloc.start();result=fn();_,p=tracemalloc.get_traced_memory();tracemalloc.stop();return p,result

def run(seed,example=False):
 b,s,q,truth,labels,pins,w,places,fixed,roots,mids=create(seed);x=Session(b,s);rr=x.query(q);full=encode_result(rr,x);base=store_base(full,x,q).next_base;assert base is not None
 rows=[]
 for stage in STAGES:
  old=rr;oldbase=base;oldfull=full;before_epoch=x.epoch;before_gen=x.generation
  s,x,detail=step(stage,b,s,pins,places,roots,mids)
  t=time.perf_counter_ns();rr=x.query(q);queryms=(time.perf_counter_ns()-t)/1e6;assert rr.status=='complete';flat=x.query(q,strategy='flat');assert rr.semantic()==flat.semantic()
  fems,full=median(lambda:encode_result(rr,x));assert encode_result(flat,x)==full
  fdms,prior=median(lambda:unpack(full));assert prior==rr.wire()
  fvms,v=median(lambda:verify_live(full,x,q),2);assert v.status=='verified_candidate_read' and v.canonical==prior
  dems,d=median(lambda:make_delta(oldbase.raw,full,oldbase.request_pin));ddms,new=median(lambda:apply_delta(oldbase.raw,d,oldbase.request_pin));assert new==full
  dvms,v=median(lambda:verify_delta(oldbase,d,x,q),2);assert v.status=='verified_candidate_delta' and v.canonical==prior and v.next_base.raw==full and not v.execution_permitted and not v.source_authority;base=v.next_base
  # Separate traced peak of codec operations, excludes persisted source state.
  fep,_=trace(lambda:encode_result(rr,x));fdp,_=trace(lambda:unpack(full));dep,_=trace(lambda:make_delta(oldbase.raw,full,oldbase.request_pin));ddp,_=trace(lambda:apply_delta(oldbase.raw,d,oldbase.request_pin))
  packet=json.loads(d);tables={}
  for k,v in packet['tables'].items():
   seq=expand_rows(v['rows'],CAP[k]);reuse=sum(type(i)is int for i in seq);tables[k]={'retained':reuse,'introduced':len(seq)-reuse,'removed':len(v['removed']),'rows':len(seq),'runs':sum(type(i)is dict for i in v['rows'])}
  proposals=dict(prior=sum(o.proposal is not None for o in old.outcomes),new=sum(o.proposal is not None for o in rr.outcomes),preserved=sum(a.proposal is not None and a.proposal==b.proposal for a,b in zip(old.outcomes,rr.outcomes)),removed=sum(a.proposal is not None and b.proposal is None for a,b in zip(old.outcomes,rr.outcomes)),changed_identity=sum(a.proposal is not None and b.proposal is not None and a.proposal!=b.proposal for a,b in zip(old.outcomes,rr.outcomes)),newly_selected=sum(a.proposal is None and b.proposal is not None for a,b in zip(old.outcomes,rr.outcomes)))
  # Prior base cannot be consumed as a current source result after epoch change,
  # even when M digest did not change; reordered/replayed delta rejected.
  assert store_base(oldfull,x,q).status=='stale';assert verify_delta(base,d,x,q).status=='stale'
  row=dict(seed=seed,width=w,roots=len(roots),requests=len(q),stage=stage,source_change=detail,from_epoch=before_epoch,to_epoch=x.epoch,same_M_digest=before_gen==x.generation,base_generation=before_gen,new_generation=x.generation,base_sha=sha(oldfull),new_sha=sha(full),delta_sha=sha(d),full_bytes=len(full),delta_bytes=len(d),saved=1-len(d)/len(full),full_encode_ms=fems,full_decode_ms=fdms,full_verify_ms=fvms,delta_encode_ms=dems,delta_decode_ms=ddms,delta_verify_ms=dvms,query_ms=queryms,full_encode_peak=fep,full_decode_peak=fdp,delta_encode_peak=dep,delta_decode_peak=ddp,affected=len(packet['affected_outcomes']),affected_indices=packet['affected_outcomes'],tables=tables,proposals=proposals,all_parity=True)
  rows.append(row);print(seed,w,stage,'full/delta',len(full),len(d),'affected',row['affected'],'sameM',row['same_M_digest'],'verify',round(fvms,2),round(dvms,2),flush=True)
  if example and stage=='hidden_competitor':
   Path('example.base.json').write_bytes(oldfull);Path('example.delta.json').write_bytes(d);Path('example.next.json').write_bytes(full)
 return rows
if __name__=='__main__':
 stage=sys.argv[1];seeds=DEV if stage=='dev' else HELD if stage=='held' else None;assert seeds is not None
 if stage=='held':
  for line in Path('CODE_SHA256').read_text().splitlines():h,f=line.split();assert sha256(Path(f).read_bytes()).hexdigest()==h
 rows=[]
 for seed in seeds:rows+=run(seed,example=stage=='held' and seed==seeds[0]);Path(stage+'.json').write_text(json.dumps(rows,indent=2,sort_keys=True))
