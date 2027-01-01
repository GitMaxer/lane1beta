"""Measure transient Python allocation separately from timing trials."""
import json,tracemalloc
from pathlib import Path
from time import perf_counter_ns
from ..purple_integer_issued_query_jan01.world import make
from ..purple_shared_basis_jan01.codec import Policy,LATTICE
from ..purple_persistent_shared_jan01.body import Body
from ..purple_geometric_bitplanes_jan01.transport import Envelope
from ..purple_vector_lattice_jan01.decode import words
from .adic import image_encode,image_decode,work_bound
def run():
 rows=[]
 for seed,n,regime,c in ((27361,48,'repeated',24),(27363,96,'correlated',48),(27367,128,'unstructured',64)):
    o,*_=make(seed,n,regime,c);b=Body.open(o,Policy(('sense',),seed,'geo',True,lattice_bits=40),4<<20,cache_budget=448<<10,pair_budget=0,share_metadata=True);d=b.gate.issued.memory.templates
    ps=[p for p in b.gate.issued.pages if p.mode==LATTICE];p=max(ps,key=lambda p:Envelope.from_page(p,b.gate.policy,d).layout(b.gate.policy).r);l=Envelope.from_page(p,b.gate.policy,d).layout(b.gate.policy);y=words(p.payload,p.width)
    tracemalloc.start();a=image_encode(l,y,8);_,peak=tracemalloc.get_traced_memory();tracemalloc.stop()
    tracemalloc.start();v,r=image_decode(l,8,a[8][0]);_,dp=tracemalloc.get_traced_memory();tracemalloc.stop()
    assert (v==(y//2)%256).all() and max(peak,dp)<=work_bound(l,8)
    rows.append(dict(seed=seed,width=l.width,columns=l.r,ranks=r,encode_python_peak=peak,decode_python_peak=dp,conservative_modeled=work_bound(l,8)))
 return rows
if __name__=='__main__':
 out=run();print(out);(Path(__file__).parent/'workspace.json').write_text(json.dumps(out,indent=2)+'\n')
