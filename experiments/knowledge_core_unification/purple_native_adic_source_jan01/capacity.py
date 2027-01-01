"""Fresh immutable capacity cut: W44 initial combined + 2048 bytes.
Fixed before held transactions, chosen independently of any held outcomes.
Compare exact original unbounded, previous W44, new fixed8, strongest flat.
"""
from pathlib import Path
import json
from ..purple_integer_issued_query_jan01.world import make
from ..purple_compact_relational_cue_jan01.world import write_packet
from ..purple_hkb_delta_issuance_jan01.issuance import Write
from ..purple_shared_basis_jan01.codec import Policy
from ..purple_persistent_shared_jan01.body import Body
from ..purple_persistent_shared_jan01.gate import combined_cost
from ..hkb.lattice import Field
from ..hkb.hybrid_benchmark import key
from ..purple_transport_memory_jan01.test_transport import original_wire,raw_count
from ..purple_direct_transport_jan01.gate import TransportGate as Prior,verify as verify_prior
from .gate import TransportGate,verify
P=Path(__file__).parent
SEEDS=(27781,27783,27787)
SLACK=2048
def run():
 rows=[]
 for seed in SEEDS:
    pol=Policy(('sense',),seed,'geo',True,lattice_bits=40)
    o,*_=make(seed,128,'unstructured',64);prior0=Prior(o,pol,4<<20,'geo',cache_budget=448<<10,pair_budget=0,read_mode='bitset');cap=prior0.allocation()['combined']+SLACK;del prior0,o
    o,f,p,r=make(seed,128,'unstructured',64);ref=Body.open(o,pol,4<<20,cache_budget=448<<10,pair_budget=0,share_metadata=True);ids=list(f);loc=p[ids[3]];small=Field(tuple(f[ids[3]].rows[:14]));ops=tuple(Write(write_packet('spare',z,small,loc,0),None)for z in ('red','blue'));old=ref.gate.issued;keys=tuple(old.memory._index)+(key('spare',loc),);x=ref.write(ops);assert x.status=='source_and_memory_current'and x.generation!=old.generation;target=ref.gate.issued.read_batch(keys);assert all(s=='recovered'for s,_ in target)and len(target[-1][1].rows)==14;result=[]
    for cls,method,carrier,ver in ((Prior,'geo','geo',verify_prior),(TransportGate,'adic','geo',verify),(Prior,'generic','flat',verify_prior)):
        o,*_=make(seed,128,'unstructured',64);policy=Policy(('sense',),seed,carrier,True,lattice_bits=40);g=cls(o,policy,cap,method,cache_budget=448<<10 if carrier=='geo'else 0,pair_budget=0,read_mode='bitset',**({'restore_mode':'native'}if cls is TransportGate else{}));old=g.issued;n=len(o._journal);initial=g.allocation()['combined'];v=g.write(ops);assert len(o._journal)-n==2 and o.dumps()==ref.owner.dumps()and g.combined_budget==cap and not old.current()
        exact=None;required=None
        if v.status=='source_and_memory_current':
            out=g.issued.read_batch(keys);assert out==target and g.issued.current()and g.allocation()['combined']<=cap;exact=True
            if carrier=='geo':assert original_wire(g.issued)==ref.gate.issued.memory.wire()
        else:
            pending=g.pending;m,stats=g.build_candidate(pending);ver(m,pending.root,pending.count,g.cache,g.stats,g.issued,g._page_pins);required=combined_cost(m,g.incidence,pending.root)['combined'];assert required>cap and len(o._journal)-n==2 and g.pending is pending
            assert old.read_batch((keys[0],))==(('stale_or_pending',None),);v2=g.resume();assert v2.status==v.status and len(o._journal)-n==2
        assert raw_count(g)==0;result.append(dict(method=method,carrier=carrier,initial=initial,after=g.allocation()['combined'],candidate_required=required,status=v.status,new_and_all_old_exact=exact,direct_digest_verified=g.stats.get('direct_digest_verified',0),commit_calls=g.stats['commit_calls']))
    row=dict(seed=seed,cap=cap,slack=SLACK,original_required_after=ref.gate.allocation()['combined'],new_facets=14,old_keys=len(keys)-1,results=result);rows.append(row);print(row,flush=True)
 (P/'capacity.json').write_text(json.dumps(rows,indent=2)+'\n')
if __name__=='__main__':run()
