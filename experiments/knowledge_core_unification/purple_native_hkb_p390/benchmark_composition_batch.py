"""Actual HKB scaled batch composition with independent authored source graphs."""
import argparse,hashlib,json,random,time,statistics
from pathlib import Path
from dataclasses import asdict
from collections import Counter
from unittest.mock import patch
from ..hkb.body import KnowledgeBody,_receipt
from ..hkb.hybrid_pages import HybridMemory
from ..hkb.contract import encode
from ..purple_hkb_public_interface_jan01.interface import BodyInterface,Write
from . import composed_palette as cp
from . import composition_batch as cb
from .source_calibration import fit
V={'quartz lamp':(1.,)+(0.,)*63,'obsidian lamp':(0.,1.)+(0.,)*62}
CONTEXTS=('visible','infrared')
SPECS=((14711,24),(14717,48),(14723,96))
METHODS=('uncached-hybrid','uncached-flat-eager','batch-hybrid','batch-flat-eager','batch-flat-index')
def build(seed,n,width):
 rng=random.Random(seed);roots=[f'r{i:03}'for i in range(n)];hubs=[f'h{i:03}'for i in range(max(4,n//8))];records=[f'p{i:03}'for i in range(max(8,n//4))]
 ids=['quartz','obsidian','sensor','amb-root','weak-root','unknown-root']+roots+hubs+records
 owner=KnowledgeBody(f'composition-scale-{seed}',ids,{cp.PRED:cp.ROLES,cp.ALIAS:cp.ROLES})
 for s,l in [('quartz',56),('obsidian',8)]:
  for group in cp.GROUPS:owner.write(cp.event_packet(s,'visible',l,group))
 values={(r,c):rng.choice(('high','low'))for r in records for c in CONTEXTS}
 values[records[0],'visible']='high';values[records[1],'visible']='low'
 for(s,c),value in values.items():
  for group in cp.GROUPS:owner.write(cp.event_packet(s,c,56 if value=='high'else 8,group))
 m=cp.ComposedMemory(width,BodyInterface(HybridMemory.acquire(owner,(cp.PRED,cp.ALIAS),width=width,seed=18731),owner));theta=fit(m,cp.FIXTURES,V.__getitem__)
 hubmap={(h,c):rng.choice(records)for h in hubs for c in CONTEXTS}
 hubmap[hubs[0],'visible']=records[0];hubmap[hubs[1],'visible']=records[1]
 aliases=[(h,c,r,0,'')for(h,c),r in hubmap.items()];routes={}
 for i,s in enumerate(roots):
  if i<4:c='visible';dest=hubs[0 if i<2 else 1];hops=2
  else:
   c=rng.choice(CONTEXTS);hops=1 if i%2==0 else 2;dest=rng.choice(records if hops==1 else hubs)
  routes[s]=(c,hops,dest);aliases.append((s,c,dest,0,''))
 aliases.extend([('amb-root','visible',records[0],0,'.a'),('amb-root','visible',records[1],0,'.b')])
 for i in range(0,len(aliases),32):
  r=m.aliases(tuple(aliases[i:i+32]));assert r.status=='source_and_memory_current'
 weak=m.interface.write((Write(cp.alias_packet('weak-root','visible',records[0],cp.GROUPS[0]),None),));assert weak.status=='source_and_memory_current'
 requests=tuple((s,c,hops,False)for s,(c,hops,dest)in routes.items())+(('amb-root','visible',1,False),('weak-root','visible',1,False),('unknown-root','visible',1,False),(roots[0],'infrared',2,False),(roots[0],'visible',1,False),(roots[0],'visible',2,True))
 def expected(blocked=()):
  out=[]
  for s,(c,hops,dest)in routes.items():
   out.append(None if hops==2 and (dest,c)in blocked else values[(hubmap[dest,c]if hops==2 else dest),c])
  return tuple(out)+(None,)*6
 before=expected()
 def update():
  assert m.aliases(((hubs[0],'visible',records[1],1,''),)).status=='source_and_memory_current'
  hubmap[hubs[0],'visible']=records[1]
  assert m.revoke_alias(hubs[1],'visible').status=='source_and_memory_current'
  after=expected(((hubs[1],'visible'),))
  return after
 return m,theta,requests,before,update

def method(m,t,req,name):
 h=t.fingerprint
 if name.startswith('uncached'):
  fl=name=='uncached-flat-eager'
  rs=tuple(cp.compose(m,t,h,s,c,k,flat=fl,uncertain=u)for s,c,k,u in req)
  return rs,dict(source_probes_computed=sum(r['dag']['probes_computed']for r in rs if r['dag']),source_probes_used=sum(r['dag']['probes_used']for r in rs if r['dag']),equivalent_route_dag_bytes=sum(len(encode(r['dag']))for r in rs if r['dag']))
 b=cb.compose_many(m,t,h,req,flat_fields=name!='batch-hybrid',graph_strategy='flat'if name=='batch-flat-eager'else 'source_index')
 assert b['status']=='complete_current'
 return b['receipts'],b['metrics']

def sem(r):
 dag=r['dag']
 return (r['status'],r['value'],r['vector'],r.get('ordered_endpoints'),None if dag is None else dag['outcomes'],None if dag is None else dag['edges'])

def verify(results,expected):
 a,fl=results['uncached-hybrid'],results['uncached-flat-eager']
 assert results['batch-hybrid']==a and results['batch-flat-eager']==fl
 for i in range(len(expected)):
  assert all(r[i]['value']==expected[i] and not r[i]['source_authority']and not r[i]['execution_permitted']for r in results.values())
  assert all(sem(r[i])==sem(a[i])for r in results.values())
 return dict(rows=len(expected),positive=sum(v is not None for v in expected),refused=sum(v is None for v in expected),exact_hybrid_receipts=len(expected),exact_flat_receipts=len(expected),all_methods_semantic_parity=len(expected))

def counts(m,t,req,name):
 count=Counter();hf,ff=cp.hybrid_field,cp.flat_field;orig=m.read
 def h(*a,**kw):count['hybrid_field_calls']+=1;return hf(*a,**kw)
 def f(*a,**kw):count['exact_flat_field_calls']+=1;return ff(*a,**kw)
 def read(*a,**kw):count['calibration_palette_reads']+=1;return orig(*a,**kw)
 with patch.object(cp,'hybrid_field',h),patch.object(cp,'flat_field',f),patch.object(m,'read',read):
  method(m,t,req,name)
 return dict(count)

def state(m):
 mm=m.interface.gate.issued.memory
 return dict(epoch=mm.epoch,generation=mm.generation,pages=len(mm.blocks),signal_bytes=sum(len(p.signal)for p in mm.blocks),source_active=len(m.owner._active),source_annotation_receipt_bytes=sum(len(encode(asdict(r)))+len(encode(_receipt(pin)))for pin,r in m.owner._active.values()))
def run(specs=SPECS,reps=3):
 reports=[]
 for seed,n in specs:
  for w in (256,512):
   m,t,req,before,update=build(seed,n,w);phases=[]
   for phase in ('acquire','update'):
    expected=before if phase=='acquire'else update();pin=m.pin()
    results={};sample={k:[]for k in METHODS};met={}
    for rep in range(reps if phase=='acquire'else 1):
     order=METHODS[rep%len(METHODS):]+METHODS[:rep%len(METHODS)]
     for name in order:
      cpu=time.process_time_ns();wall=time.perf_counter_ns();rs,metrics=method(m,t,req,name)
      elapsed=(time.process_time_ns()-cpu,time.perf_counter_ns()-wall);assert m.pin()==pin
      if name in results:assert rs==results[name]
      else:results[name]=rs;met[name]=metrics
      sample[name].append(elapsed)
    outcome=verify(results,expected)
    metrics={name:dict(cpu_ms_median=statistics.median(v[0]for v in times)/1e6,wall_ms_median=statistics.median(v[1]for v in times)/1e6,rotation_repetitions=len(times),returned_receipt_bytes=len(encode(results[name])),**met[name])for name,times in sample.items()}
    if phase=='acquire':
     for name in METHODS:metrics[name]['actual_calls']=counts(m,t,req,name)
    changed=sum(a!=b for a,b in zip(before,expected))
    phases.append(dict(phase=phase,**outcome,expected_changed_from_acquire=changed,memory=state(m),metrics=metrics,semantic_digest=hashlib.sha256(encode([sem(r)for r in results['batch-hybrid']])).hexdigest()))
    print(seed,n,w,phase,outcome,flush=True)
   reports.append(dict(seed=seed,roots=n,width=w,queries=len(req),phases=phases))
 return dict(scope='actual detached source graph+geometry batch, independently generated synthetic observations, no native ticks',physical_ticks=0,reports=reports)
def main():
 p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('--reps',type=int,default=3);p.add_argument('--smoke',action='store_true');a=p.parse_args()
 d=run(SPECS[:1]if a.smoke else SPECS,a.reps);a.out.write_text(json.dumps(d,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
