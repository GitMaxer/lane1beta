"""Independent actual source/compact carrier integration cost; exact matched
stock vs persistent source with identical policy/M, no hidden raw duplicate."""
from pathlib import Path
from time import perf_counter
from hashlib import sha256
from unittest.mock import patch
import subprocess,sys,json,resource,os
from ..hkb.bound_world import world,report,HOME
from ..hkb.body import _receipt
from ..hkb.superposition import _probe
from ..hkb.joint import factual
from ..hkb.contract import encode
from ..purple_hkb_public_interface_jan01.interface import Write,Revoke
from ..purple_compact_sole_jan01.gate import CompactGate
from ..purple_compact_sole_jan01.carrier import CodecPolicy
from ..purple_hkb_persistent_atlas_jan01.atlas import PersistentAtlas,bootstrap
from ..purple_hkb_compact_issuance_jan01.accounting import heap
from .gate import PersistentCompactGate
from ..purple_hkb_sparse_route_certificate_jan01.adapter import Route
from ..purple_hkb_fast_bridge_jan01.bridge import Endpoint
CASES=((20761,64,'compact'),(20767,256,'compact'),(20773,512,'flat'),(20789,1200,'flat'))
def key(k):return (*HOME,'sense','agent',k,'patient')
def sha(x):return sha256(x).hexdigest()
def child(seed,n,rep,mode):
 w=world(seed,n,reserved=('new-0','new-1'));o=w.body;p=CodecPolicy(('sense',),seed,representation=rep,locality='context'if rep=='compact'else'direct',column_cache_budget=1<<20,decision_cache_budget=1<<19);t=perf_counter()
 if mode=='persistent':PersistentAtlas.attach(o);b=PersistentCompactGate(o,p,50_000_000)
 else:b=CompactGate(o,p,50_000_000)
 cold=(perf_counter()-t)*1e3;rows=[];q=tuple(_probe(key('held-'+str(i))).wire()for i in range(10));rr=(Route(HOME,'sense','agent','patient',factual(o,_probe(key('held-0'))).paired),)
 for phase in ('initial','acquire','revision','revoke','wide_revision','wide_revoke','rollback'):
  if phase=='initial':ops=()
  elif phase=='acquire':ops=tuple(Write(report('new-'+str(i),g,'new-'+str(i),w.states['held-'+str(i)]),None)for i in range(2)for g in ('red','blue'))
  elif phase=='revision':ops=tuple(Write(report('obs-held-11',g,'held-11',w.states['held-12'],revision=1),0)for g in ('red','blue'))
  elif phase=='revoke':ops=(Revoke(_receipt(o._active['new-0.red'][0])),)
  elif phase=='wide_revision':ops=tuple(Write(report('obs-held-'+str(i),g,'held-'+str(i),w.states['held-'+str(i+1)],revision=1),0)for i in range(16,32)for g in ('red','blue'))
  elif phase=='wide_revoke':ops=tuple(Revoke(_receipt(o._active['obs-held-'+str(i)+'.'+g][0]))for i in range(32,44)for g in ('red','blue'))
  else:
   op=Write(report('obs-held-45','red','held-45',w.states['held-46'],revision=1),0);ops=(op,Write(op.packet,-1))
  stat=b._state();j=o.dumps();actual_source_ms=0.;start=perf_counter();old=b.commit
  if ops:
   def measured(plan):
    nonlocal actual_source_ms
    a=perf_counter()
    try:return old(plan)
    finally:actual_source_ms+=(perf_counter()-a)*1e3
   with patch.object(b,'commit',side_effect=measured):
    if phase=='rollback':
     try:b.write(ops);raise AssertionError('rollback was not enforced')
     except ValueError:pass
     assert b._state()==stat and o.dumps()==j
    else:assert b.write(ops).status=='source_and_memory_current'
  total=(perf_counter()-start)*1e3
  t=perf_counter();reads=[b.read(x).wire()for x in q];e=Endpoint(b);proposal=e.issue_proposal(rr,top_k=4,max_pages=256);verify=Endpoint(b).receive_proposal(proposal,rr,top_k=4,max_pages=256);assert verify.canonical==proposal;query_ms=(perf_counter()-t)*1e3
  rows.append(dict(phase=phase,operations=len(ops),source_ms=actual_source_ms,total_ms=total,query_ms=query_ms,state=b._state(),journal_sha=sha(o.dumps()),reads_sha=sha(encode([sha(x)for x in reads])),proposal_sha=sha(proposal),atlas_root=bootstrap(o).seal.hex(),allocation=b.allocation(),heap=heap(b),source_heap=heap(o),hwm_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
 return dict(seed=seed,n=n,rep=rep,mode=mode,cold_ms=cold,rows=rows)
if __name__=='__main__':
 if len(sys.argv)>1:
  seed,n,rep,mode=sys.argv[1:];print(json.dumps(child(int(seed),int(n),rep,mode)),flush=True)
 else:
  out=[];p=Path(__file__).with_name('results.json')
  for seed,n,rep in CASES:
   arms=[]
   for mode in ('stock','persistent'):
    try:
     sp=subprocess.run([sys.executable,'-m',__spec__.name,str(seed),str(n),rep,mode],capture_output=True,check=True,timeout=240,env=os.environ|{'OPENBLAS_NUM_THREADS':'1'})
     arm=json.loads(sp.stdout);arms.append(arm);print(seed,n,rep,mode,flush=True)
    except subprocess.TimeoutExpired:arms.append(dict(seed=seed,n=n,rep=rep,mode=mode,timeout_seconds=240));print(seed,n,rep,mode,'timeout',flush=True)
   if all('rows'in a for a in arms):
    for a,b in zip(arms[0]['rows'],arms[1]['rows'],strict=True):assert all(a[k]==b[k]for k in ('phase','state','journal_sha','reads_sha','proposal_sha','atlas_root')),(seed,a['phase'])
   out.extend(arms);p.write_text(json.dumps(out,indent=2)+'\n')
