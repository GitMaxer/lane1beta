"""Fresh independent carrier interchange controls, not native science."""
from pathlib import Path
from time import perf_counter
from collections import defaultdict
import json
from . import bridge as bx
from ..hkb.bound_world import world,HOME,report
from ..hkb.superposition import Memory,_probe
from ..hkb.hybrid_pages import HybridMemory
from ..hkb.budget_pages import BudgetMemory
from ..hkb.body import _receipt
from ..hkb.joint import factual
from ..purple_hkb_public_interface_jan01.interface import BodyInterface,Write,Revoke
from ..purple_compact_sole_jan01.carrier import CodecPolicy
from ..purple_compact_sole_jan01.gate import CompactGate
from ..purple_hkb_sparse_route_certificate_jan01.adapter import Route

CASES=(20271,20287,20301)
CARRIERS=('stock','hybrid','budget','sole_compact','sole_flat')
def make(seed,carrier):
 w=world(seed,12,reserved=('new-0','new-1'));o=w.body
 if carrier=='stock':b=BodyInterface(Memory.acquire(o,('sense',),seed=seed,width=256),o)
 elif carrier=='hybrid':b=BodyInterface(HybridMemory.acquire(o,('sense',),seed=seed,width=512),o)
 elif carrier=='budget':b=BodyInterface(BudgetMemory.acquire(o,('sense',),seed=seed,budget=20000,optimize='memory'),o)
 else:
  rep='compact' if carrier=='sole_compact' else 'flat';b=CompactGate(o,CodecPolicy(('sense',),seed,representation=rep,locality='context' if rep=='compact' else 'direct',column_cache_budget=1<<20,decision_cache_budget=1<<19),500000)
 return w,b

def key(k):return (*HOME,'sense','agent',k,'patient')
def semantic_read(x):
 z=bx.parse(x);f=z['body'];g=f['geometry'];return (f['factual'],g['status'],g['address'],g['levels'],g['proof'],f['uncertainty'])
def semantic_prop(x):
 z=bx.parse(x)['body'];return (z['status'],z['selected'],[(a['status'],a['candidate'],a['eligible'],sorted((h['address'],h['coverage'],h['support'],h['pins'],h['proof']) for h in a['hits'])) for a in z['routes']])
def run():
 results=[]
 for seed in CASES:
  cases={k:make(seed,k) for k in CARRIERS}
  for phase in ('initial','acquire','revision','revoke'):
   expected=None
   for typ,(w,b) in cases.items():
    if phase=='acquire': b.write(tuple(Write(report('new-'+str(i),g,'new-'+str(i),w.states['held-'+str(i)]),None)for i in range(2)for g in ('blue','red')))
    if phase=='revision':b.write(tuple(Write(report('new-0',g,'new-0',w.states['held-2'],revision=1),0)for g in ('blue','red')))
    if phase=='revoke':b.write(tuple(Revoke(_receipt(w.body._active['new-1.'+g][0]))for g in ('blue','red')))
    q=[_probe(key(k)).wire() for k in tuple('held-'+str(i)for i in range(12))+('new-0','new-1','ghost') if k!='ghost']
    routes=[(Route(HOME,'sense','agent','patient',factual(w.body,_probe(key('held-'+str(i)))).paired),) for i in range(3)];routes.append(tuple(r[0]for r in routes))
    sm=[];rt=[];wire=0;t=perf_counter()
    for packet in q:
     a=bx.issue_read(b,packet);c=bx.pack_snapshot(a);assert bx.receive_read(c,b,packet).canonical==a;sm.append(semantic_read(a));wire+=len(a)
    for r in routes:
     a=bx.issue_proposal(b,r,top_k=16);c=bx.pack_snapshot(a);assert bx.receive_proposal(c,b,r,top_k=16).canonical==a;rt.append(semantic_prop(a));wire+=len(a)
    dt=(perf_counter()-t)*1e3;s=(sm,rt,bx.state(b)[0::2]);truth=(s,)
    if expected is None:expected=truth
    else:assert truth==expected,(seed,phase,typ)
    results.append(dict(seed=seed,phase=phase,carrier=typ,verified_reads=len(q),verified_proposals=len(routes),exact_semantic_and_source_pin_parity=True,elapsed_issue_pack_receive_ms=dt,total_full_envelope_bytes=wire))
 return results
if __name__=='__main__':
 out=run();Path(__file__).with_name('results.json').write_text(json.dumps(out,indent=2)+'\n');print('panels',len(out),'reads',sum(x['verified_reads']for x in out),'proposals',sum(x['verified_proposals']for x in out))
