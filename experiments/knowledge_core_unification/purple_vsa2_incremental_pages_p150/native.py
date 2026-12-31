import argparse,json,random,time,statistics
from hashlib import sha256
from pathlib import Path
import numpy as np
from .refresh import Refresh
from ..purple_vsa2_source_plan_p146.fixture import high_fixture
from ..purple_vsa2_stable_sense_pages_p134.native import WORDS,DOMAINS
from ..purple_vsa2_stable_sense_pages_p134.stable import Stable
from ..purple_vsa2_context_sense_p124.sense import Evidence
from ..purple_vsa2_compositional_source_p113.native import capture
from ..hmce.vsa2_projector.role_orientation import ASSETS
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
SEEDS=(10603,10607)
def run(core,seed):
    g,l,d,s,j,a=high_fixture(core,seed);stock=a.base;m=stock.memory;old=Refresh.compile(m,512,seed,stock);assert old.pin==stock.pin
    start=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));states=[]
    # actual independent source conflict, revoke, local support loss and restoration, append new address.
    for i,word in enumerate((WORDS[0],WORDS[17],WORDS[33])):
        d='d'+str(i);r=Evidence(capture(core,'Una','Viktor',word,DOMAINS[d]+'.')[-1],f'p150-conflict-{i}',word,d,'unrelated-new-sense')
        m=m.write(r,expected_digest=m.digest);states.append(('conflict',m))
        m=m.revoke(r.source,r.revision,expected_digest=m.digest);states.append(('revoke-conflict',m))
    row=next(r for r in m.rows if r.lexical==WORDS[0] and r.domain=='d0');m=m.revoke(row.source,row.revision,expected_digest=m.digest);states.append(('withdraw-support',m))
    r=Evidence(capture(core,'Nora','Vanya',WORDS[0],DOMAINS['d0']+'.')[-1],'p150-restored',WORDS[0],'d0',row.sense)
    m=m.write(r,expected_digest=m.digest);states.append(('restore-support',m))
    for i,(x,y) in enumerate((('Ruth','Tomas'),('Iona','Valentin'))):
        r=Evidence(capture(core,x,y,'described',DOMAINS['d0']+'.')[-1],f'p150-append-{i}','described','d0','sense-new-d0')
        m=m.write(r,expected_digest=m.digest);states.append(('append',m))
    # Stress all occupied pages after local edits. Existing source receipt revocation only.
    future=Stable.compile(m,512,seed,False,stock)
    for _,cells in future.layout:
        row=next((r for r in m.rows if (r.lexical,r.domain) in cells),None)
        if row is not None:m=m.revoke(row.source,row.revision,expected_digest=m.digest)
    states.append(('bulk-revoke',m))
    results=[];rng=random.Random(seed)
    for name,m in states:
        times={k:[] for k in ('stock','refresh')};objects={}
        for _ in range(3):
            modes=list(times);rng.shuffle(modes)
            for k in modes:
                t=time.perf_counter();z=Stable.compile(m,512,seed,False,stock) if k=='stock' else Refresh.compile(m,512,seed,old);times[k].append(time.perf_counter()-t);objects[k]=z
        A,B=objects['stock'],objects['refresh'];assert A.pin==B.pin and A.labels==B.labels and A.layout==B.layout and tuple(A._index.items())==tuple(B._index.items())
        assert [x.vector_blob for x in A.pages]==[x.vector_blob for x in B.pages];keys=sorted(A._index)+[('unknown','d0')]
        # Exact scalar read outcomes across every live address; avoid double RNG if numerical bytes equal by design? Full explicit parity.
        assert [A.read(*k) for k in keys]==[B.read(*k) for k in keys]
        unchanged=sum(x is y for x,y in zip(old.pages,B.pages));prior=len(old.pages);med={k:statistics.median(v) for k,v in times.items()}
        results.append(dict(operation=name,pages=len(B.pages),prior=prior,reused=unchanged,pin=B.pin,read_keys=len(keys),times=med,ratio=med['stock']/med['refresh']))
        print(seed,name,unchanged,prior,med,flush=True);old=B;stock=A
    assert start==(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))
    return dict(seed=seed,physical_ticks=0,rows=results,gate=statistics.median(r['ratio'] for r in results if r['operation']!='bulk-revoke')>=3)
def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
    runtime=runtime_package_sha256(Path(__file__).resolve().parents[3]);assert runtime==('87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71',233)
    torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    core=Flat(a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:r=run(core,a.seed);a.out.write_text(json.dumps(dict(scope='P150_incremental_fixed_pages',runtime=runtime,assets=ASSETS,seeds={str(a.seed):r}),indent=2,sort_keys=True)+'\n')
    finally:core.close()
if __name__=='__main__':main()
