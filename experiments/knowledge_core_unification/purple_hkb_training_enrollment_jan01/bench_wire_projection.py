from pathlib import Path
import json,time,statistics,zlib,numpy as np
from ..hkb.contract import require
from ..hkb.body import KnowledgeBody
from ..purple_hkb_deep_law_jan01.histories import World,SCHEMA
from ..purple_hkb_fast_tape_jan01.law import train
from ..purple_hkb_compact_issuance_jan01.accounting import heap
from .bench_consolidation import make
from .projection import scope_grid,project
from .wire_projection import WireOperator
from .bench_projection import timing

def run(seed,rep):
    w=World(seed);o=KnowledgeBody('wire-projection-'+str(seed),sorted({i for s in w.fit+w.cal for i in s.ids}),SCHEMA,deep_limit=4096);w.install(o,w.fit,(0,1,2),'fit');w.install(o,w.cal,(0,1,2),'cal');obs=make(o,seed,rep)
    _,_,chosen,_,_=train(obs.tape,seed,features=(8,17));rows=[]
    for f in (8,17):
        law=chosen.get(f);require(law is not None and law.current(),'actual source operator');s=law.spec
        full=WireOperator.from_spec(s,law.support);compressed=zlib.compress(full.raw,9);require(zlib.decompress(compressed)==full.raw,'exact local lossless control')
        for label,restrict in [('one_axis',{0:(3,)}),('two_fixed',{0:(3,),1:(2,)}),('two_half',{0:(2,3),1:(1,2)}),('three_fixed',{0:(3,),1:(2,),2:(1,)})]:
            support=tuple(restrict.get(i,v)for i,v in enumerate(law.support));grid=scope_grid(s.shape,support);p=WireOperator.from_spec(s,support);old,_=project(s,support)
            a,pt=timing(lambda:p.predict(grid));b,bt=timing(lambda:full.predict(grid));c,rt=timing(lambda:s.predict(grid));require(a.tobytes()==b.tobytes()==c.tobytes(),'raw+compact full+projected actual exact grid')
            rows.append(dict(feature=f,family=s.family,scope=label,cells=len(grid),raw_heap=heap(s),legacy_projection_heap=heap(old),compact_full_heap=heap(full),scoped_heap=heap(p),full_wire=len(full.raw),scoped_wire=len(p.raw),full_zlib=len(compressed),raw_ms=rt,full_wire_ms=bt,scoped_wire_ms=pt))
            print(seed,rep,f,label,rows[-1],flush=True)
    return dict(seed=seed,rep=rep,rows=rows)
if __name__=='__main__':
    import sys
    seed=int(sys.argv[1]);rep=sys.argv[2];r=run(seed,rep);Path('wire_projection_'+str(seed)+'.json').write_text(json.dumps(r,indent=2)+'\n')
