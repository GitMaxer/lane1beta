"""Fresh prereg second weak-witness capacity stress, same absolute geo cap.
No new qualified fact claimed: two distinct weak single witnesses.
"""
from pathlib import Path
import json
from ..purple_integer_issued_query_jan01.world import make,operations
from ..hkb.relation_example import event
from ..hkb.contract import LABELS,SPATIAL_EVENT
from ..purple_hkb_delta_issuance_jan01.issuance import Write
from ..purple_shared_basis_jan01.codec import Policy
from ..purple_persistent_shared_jan01.body import Body
from .gate import TransportGate
from .test_transport import original_wire,raw_count
P=Path(__file__).parent
SEEDS=(27161,27163,27167)
def run():
 rows=[]
 for seed in SEEDS:
  pol=Policy(('sense',),seed,'geo',True,lattice_bits=40);o,f,p,r=make(seed,128,'unstructured',64);ref=Body.open(o,pol,4<<20,cache_budget=448<<10,pair_budget=0,share_metadata=True);cap=ref.gate.allocation()['combined'];ids=list(f);place=p[ids[-1]];ff=f[ids[3]];extra=event('obs-spare-extra','red','spare','sense','sensor',partition='fit',revision=0,scope=place[0],context=place[1],time=place[2],version=SPATIAL_EVENT,before={},after={LABELS[i]:list(v)for i,l,v in ff.rows},before_levels={},after_levels={LABELS[i]:l for i,l,v in ff.rows});ops=(next(op for name,op in operations(f,p,r)if name=='weak_witness'),(Write(extra,None),))
  arms={}
  for mode in ('generic','geo'):
   o,*_=make(seed,128,'unstructured',64);arms[mode]=TransportGate(o,pol,cap,mode,cache_budget=448<<10,pair_budget=0)
  row=dict(seed=seed,cap=cap,initial={m:g.allocation()['combined']for m,g in arms.items()},stages=[]);oldgen=ref.gate.issued.generation
  for i,op in enumerate(ops,1):
   x=ref.write(op);assert x.status=='source_and_memory_current';assert ref.gate.issued.generation==oldgen,'weak witness changed qualified M';stage=dict(index=i,required_original=ref.gate.allocation()['combined'],results={})
   for m,g in arms.items():
    if not g.issued.current():stage['results'][m]=dict(status='still_pending_no_replay',combined=g.allocation()['combined']);continue
    n=len(g.owner._journal);y=g.write(op);assert len(g.owner._journal)-n==1 and g.owner.dumps()==ref.owner.dumps()and g.combined_budget==cap
    exact=None
    if y.status=='source_and_memory_current':assert original_wire(g.issued)==ref.gate.issued.memory.wire()and g.issued.source_seal==ref.gate.issued.source_seal;exact=True
    assert raw_count(g)==0;stage['results'][m]=dict(status=y.status,combined=g.allocation()['combined'],same_original_wire=exact,commit_calls=g.stats['commit_calls'])
   row['stages'].append(stage)
  rows.append(row);print(row,flush=True)
 (P/'double_capacity.json').write_text(json.dumps(rows,indent=2)+'\n')
if __name__=='__main__':run()
