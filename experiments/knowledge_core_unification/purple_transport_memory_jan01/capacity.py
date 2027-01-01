"""Fresh immutable-cap exact actual source recovery comparison.
Rule predeclared: cap=original carrier initial actual combined bytes.
One real weak-witness acquisition per independent world, all actual source
commits matched, no cap expansion or source replay.
"""
from pathlib import Path
import json
from ..purple_integer_issued_query_jan01.world import make,operations
from ..purple_shared_basis_jan01.codec import Policy
from ..purple_persistent_shared_jan01.body import Body
from .gate import TransportGate
from .test_transport import original_wire,raw_count
P=Path(__file__).parent
HELD=((27151,48,'repeated',24),(27153,96,'correlated',48),(27157,128,'unstructured',64))
def run():
 rows=[]
 for seed,n,regime,c in HELD:
  for carrier in ('flat','geo'):
   cache=448<<10 if carrier=='geo'else 0;pol=Policy(('sense',),seed,carrier,True,lattice_bits=40);o,f,p,r=make(seed,n,regime,c);ref=Body.open(o,pol,4<<20,cache_budget=cache,pair_budget=0,share_metadata=True);cap=ref.gate.allocation()['combined'];ops=next(op for name,op in operations(f,p,r)if name=='weak_witness');y=ref.write(ops);assert y.status=='source_and_memory_current';target=ref.gate.issued
   o,*_=make(seed,n,regime,c);base=Body.open(o,pol,cap,cache_budget=cache,pair_budget=0,share_metadata=True);before=len(base.owner._journal);x=base.write(ops);assert len(base.owner._journal)-before==len(ops)and base.owner.dumps()==ref.owner.dumps();results=[]
   for mode in ('generic','geo')if carrier=='geo'else('generic',):
    o,*_=make(seed,n,regime,c)
    try:g=TransportGate(o,pol,cap,mode,cache_budget=cache,pair_budget=0)
    except ValueError as exc:results.append(dict(method=mode,status='bootstrap_refused',reason=str(exc)));continue
    initial=g.allocation()['combined'];old=g.issued;n0=len(o._journal);v=g.write(ops);assert len(o._journal)-n0==len(ops)and o.dumps()==ref.owner.dumps()and g.combined_budget==cap and not old.current()
    same=None;retry=None
    if v.status=='source_and_memory_current':
     assert g.issued.current()and original_wire(g.issued)==target.memory.wire()and g.issued.source_seal==target.source_seal and g.allocation()['combined']<=cap;same=True
    else:
     v2=g.resume();assert len(o._journal)-n0==len(ops)and g.combined_budget==cap and g.stats['commit_calls']==1;retry=v2.status
    assert raw_count(g)==0;results.append(dict(method=mode,status=v.status,initial=initial,after=g.allocation()['combined'],same_original_wire=same,retry=retry,commit_calls=g.stats['commit_calls'],issue_calls=g.stats.get('issue_calls',0),reason=v.reason))
   row=dict(seed=seed,carrier=carrier,cap=cap,original_status=x.status,original_required_after=ref.gate.allocation()['combined'],source_writes=len(ops),results=results);rows.append(row);print(row,flush=True)
 (P/'capacity.json').write_text(json.dumps(rows,indent=2)+'\n')
if __name__=='__main__':run()
