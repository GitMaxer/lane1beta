import argparse,json,random,time,statistics
from hashlib import sha256
from pathlib import Path
import numpy as np
from .reuse import Reuse
from ..purple_vsa2_packed_global_p147.packed import Codes
from ..purple_vsa2_incremental_pages_p150.refresh import Refresh
from ..purple_vsa2_source_plan_p146.fixture import high_fixture
from ..purple_vsa2_stable_sense_pages_p134.native import WORDS,DOMAINS
from ..purple_vsa2_stable_sense_pages_p134.stable import Stable
from ..purple_vsa2_context_sense_p124.sense import Evidence
from ..purple_vsa2_compositional_source_p113.native import capture
from ..hmce.vsa2_projector.role_orientation import ASSETS
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
SEEDS=(10609,10613)
def run(core,seed):
    g,l,d,s,j,a=high_fixture(core,seed);stock=a.base;m=stock.memory;old=Refresh.compile(m,512,seed,stock)
    t=time.perf_counter();C=Codes(stock,True);cold_stock=time.perf_counter()-t
    t=time.perf_counter();R=Reuse.compile(old);cold_reuse=time.perf_counter()-t
    assert C.code_blob==R.code_blob and C.pin==R.pin
    start=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));states=[]
    for i,word in enumerate((WORDS[0],WORDS[17],WORDS[33])):
        d='d'+str(i);r=Evidence(capture(core,'Una','Viktor',word,DOMAINS[d]+'.')[-1],f'p151-conflict-{i}',word,d,'unrelated-new-sense')
        m=m.write(r,expected_digest=m.digest);states.append(('conflict',m))
        m=m.revoke(r.source,r.revision,expected_digest=m.digest);states.append(('revoke-conflict',m))
    row=next(r for r in m.rows if r.lexical==WORDS[0] and r.domain=='d0');m=m.revoke(row.source,row.revision,expected_digest=m.digest);states.append(('withdraw-support',m))
    r=Evidence(capture(core,'Nora','Vanya',WORDS[0],DOMAINS['d0']+'.')[-1],'p151-restored',WORDS[0],'d0',row.sense)
    m=m.write(r,expected_digest=m.digest);states.append(('restore-support',m))
    for i,(x,y) in enumerate((('Ruth','Tomas'),('Iona','Valentin'))):
        r=Evidence(capture(core,x,y,'described',DOMAINS['d0']+'.')[-1],f'p151-append-{i}','described','d0','sense-new-d0')
        m=m.write(r,expected_digest=m.digest);states.append(('append',m))
    results=[];rng=random.Random(seed)
    for name,m in states:
        A=Stable.compile(m,512,seed,False,stock);B=Refresh.compile(m,512,seed,old);assert A.pin==B.pin
        times={k:[] for k in ('stock','reuse')};objects={}
        for _ in range(3):
            modes=list(times);rng.shuffle(modes)
            for k in modes:
                t=time.perf_counter();z=Codes(A,True) if k=='stock' else Reuse.compile(B,R);times[k].append(time.perf_counter()-t);objects[k]=z
        X,Y=objects['stock'],objects['reuse'];assert X.pin==Y.pin and X.code_blob==Y.code_blob and tuple(X._index.items())==tuple(Y._index.items())
        keys=sorted(A._index)+[('unknown','d0')];r1=X.read_batch(keys,expected_page=A.pin,expected_code=X.pin);r2=Y.read_batch(keys,expected_page=B.pin,expected_code=Y.pin);assert r1==r2
        try:R.read_batch(keys,expected_page=B.pin,expected_code=R.pin)
        except ValueError:pass
        else:raise AssertionError('stale codebook accepted')
        same=Y.code_blob is R.code_blob;assert same==(Y.added==Y.removed==0)
        med={k:statistics.median(v) for k,v in times.items()}
        results.append(dict(operation=name,code_bytes=len(Y.code_blob),reused=Y.reused,added=Y.added,removed=Y.removed,same_blob=same,raw_scores=sum(len(z) for z in r1[1] if z is not None),parity=True,times=med,ratio=med['stock']/med['reuse']))
        print(seed,name,results[-1],flush=True);old=B;stock=A;R=Y
    assert start==(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))
    return dict(seed=seed,physical_ticks=0,cold=dict(stock=cold_stock,reuse=cold_reuse),rows=results,gate=statistics.median(r['ratio'] for r in results)>=3)
def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
    runtime=runtime_package_sha256(Path(__file__).resolve().parents[3]);assert runtime==('87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71',233)
    torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    core=Flat(a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:r=run(core,a.seed);a.out.write_text(json.dumps(dict(scope='P151_incremental_codebook',runtime=runtime,assets=ASSETS,seeds={str(a.seed):r}),indent=2,sort_keys=True)+'\n')
    finally:core.close()
if __name__=='__main__':main()
