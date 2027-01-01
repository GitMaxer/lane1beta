"""Fresh actual qualified 14-facet new fact cap recovery.
Independent dev27171 original source growth 1/2/3/4/6/8/10/12/14 facets:
1432/1624/1844/2000/2417/2737/3288/3613/4338 bytes. Choose 14 before
held seeds: between prior strong generic and geometric payload savings.
Absolute cap original geo initial combined, strong flat under same cap.
"""
from pathlib import Path
import json
from ..purple_integer_issued_query_jan01.world import make
from ..purple_compact_relational_cue_jan01.world import write_packet
from ..purple_hkb_delta_issuance_jan01.issuance import Write
from ..purple_shared_basis_jan01.codec import Policy
from ..purple_persistent_shared_jan01.body import Body
from ..hkb.lattice import Field
from ..hkb.hybrid_benchmark import key
from .gate import TransportGate
from .test_transport import original_wire,raw_count
P=Path(__file__).parent
SEEDS=(27181,27183,27187)
def run():
 rows=[]
 for seed in SEEDS:
  pol=Policy(('sense',),seed,'geo',True,lattice_bits=40);o,f,p,r=make(seed,128,'unstructured',64);ref=Body.open(o,pol,4<<20,cache_budget=448<<10,pair_budget=0,share_metadata=True);cap=ref.gate.allocation()['combined'];ids=list(f);loc=p[ids[3]];small=Field(tuple(f[ids[3]].rows[:14]));ops=tuple(Write(write_packet('spare',z,small,loc,0),None)for z in ('red','blue'));old=ref.gate.issued;keys=tuple(old.memory._index)+(key('spare',loc),);x=ref.write(ops);assert x.status=='source_and_memory_current'and x.generation!=old.generation;target=ref.gate.issued.read_batch(keys);assert all(s=='recovered'for s,_ in target)and len(target[-1][1].rows)==14
  result=[]
  for mode in ('original_geo','generic_geo','geometric_geo','original_flat','generic_flat'):
   carrier='flat'if 'flat'in mode else'geo';policy=Policy(('sense',),seed,carrier,True,lattice_bits=40);o,*_=make(seed,128,'unstructured',64);cache=448<<10 if carrier=='geo'else 0
   if mode.startswith('original'):a=Body.open(o,policy,cap,cache_budget=cache,pair_budget=0,share_metadata=True);g=a.gate;write=a.write
   else:g=TransportGate(o,policy,cap,'geo'if mode=='geometric_geo'else'generic',cache_budget=cache,pair_budget=0);write=g.write
   old=g.issued;n=len(o._journal);initial=g.allocation()['combined'];u=write(ops);assert len(o._journal)-n==2 and o.dumps()==ref.owner.dumps()and g.combined_budget==cap and not old.current()
   exact=None
   if u.status=='source_and_memory_current':
    out=g.issued.read_batch(keys);assert out==target and g.issued.current()and g.allocation()['combined']<=cap;exact=True
    if mode=='geometric_geo'or mode=='generic_geo':assert original_wire(g.issued)==ref.gate.issued.memory.wire()
   if not mode.startswith('original'):assert raw_count(g)==0
   result.append(dict(mode=mode,initial=initial,after=g.allocation()['combined'],status=u.status,new_and_all_old_exact=exact,source_epoch=u.source_epoch,generation=u.generation,reason=u.reason))
  row=dict(seed=seed,cap=cap,original_required_after=ref.gate.allocation()['combined'],new_facets=14,old_keys=len(keys)-1,results=result);rows.append(row);print(row,flush=True)
 (P/'qualified_capacity.json').write_text(json.dumps(rows,indent=2)+'\n')
if __name__=='__main__':run()
