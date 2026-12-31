import argparse,json,random,time,statistics
from hashlib import sha256
from pathlib import Path
import numpy as np
from ..purple_vsa2_resonator_p192.resonator import bipolar
from .search import Search,lib
from ..purple_vsa2_packed_factor_search_p199.search import Search as Materialized
from ..purple_vsa2_alias_common_hkb_p140.fixture import fixture
from ..purple_vsa2_alias_geometry_p143.geometry import project
from ..purple_vsa2_domain_alias_p139.alias import Aware
from ..purple_vsa2_domain_alias_p139.native import ALIASES
from ..purple_vsa2_context_sense_p124.sense import Compiled
from ..purple_vsa2_context_sense_p124.native import DOMAINS
from ..purple_vsa2_compositional_source_p113.native import capture,SCOPES
from ..hmce.vsa2_projector.scoped_orientation_bank import ContextReceipt
from ..hmce.vsa2_projector.role_orientation import ASSETS
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
SEEDS=(11047,11057)
NAMES=('Talia','Mila','Hector','Lucian','Selena','Nora','Ruth','Tomas','Iona','Valentin','Annalise','Maximilian','Genevieve','Zara','Otto','Ari')+tuple(f'Vel{chr(97+i//8)}{chr(97+i%8)}' for i in range(112))

def run(core,seed):
    start=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));G,L,D,S,M,J,A=fixture(core);aware=Aware(Compiled(M,512,seed),A);pins=(G.digest,L.digest,D.digest,S.digest,J.digest,aware.pin)
    def capture_view(a,b,action,d,scope,passive=False):
        x,y=(b,a) if passive else (a,b);mid='was '+action+' by' if passive else action;_,v,sp,h=capture(core,x,y,mid,DOMAINS[d][0 if not passive else 1]+SCOPES[scope]);r=project(G,L,D,S,J,aware,v,sp,ContextReceipt.from_observation(scope,h,v,sp),expected_source=h,expected_pins=pins);assert r.status=='candidate_only';return np.frombuffer(r.canonical,dtype='<f8').reshape(5,64),h
    results=[]
    for size in (64,128):
        names=NAMES[:size];labels=(names,names,tuple(sorted({x[1] for x in ALIASES})),tuple(sorted(DOMAINS)),tuple(sorted(SCOPES)));blocks=[{} for _ in labels]
        for i in range(size):
            alias,action,d,sense,_=ALIASES[i%8];scope=tuple(SCOPES)[i%3];a=names[i%size];b=names[(i+3)%size];v,h=capture_view(a,b,action,d,scope);keys=(a,b,action,d,scope)
            for k,(label,x) in enumerate(zip(keys,v)):
                if label in blocks[k]:assert np.array_equal(blocks[k][label],x)
                else:blocks[k][label]=x.copy()
        assert all(set(m)==set(keys) for m,keys in zip(blocks,labels));held=[]
        for i in range(12):
            alias,action,d,sense,_=ALIASES[(i*3+1)%8];scope=tuple(SCOPES)[(i+1)%3];a=names[(i*3+2)%size];b=names[(i*3+5)%size];v,h=capture_view(a,b,alias,d,scope,True);keys=(a,b,action,d,scope);held.append((v,tuple(keys0.index(k) for keys0,k in zip(labels,keys)),h))
        for w in (256,512):
            rng=np.random.default_rng(seed+w+size);R=[rng.normal(size=(64,w)) for _ in labels];books=tuple(bipolar(np.stack([m[k] for k in keys])@r) for m,keys,r in zip(blocks,labels,R));assert all(len({x.tobytes() for x in b})==len(b) for b in books);lib();t=time.perf_counter();solver=Search(books);build=time.perf_counter()-t;t=time.perf_counter();dense=Materialized(books);build_ref=time.perf_counter()-t;queries=[]
            for v,target,h in held:q=np.prod(np.stack([bipolar(x@r) for x,r in zip(v,R)]),axis=0,dtype=np.int16);queries.append((q,target,h))
            for mode in ('clean','noise10','ambiguous'):
                times={k:[] for k in ('full','packed','stream')};correct=wrong=refused=0;work=[]
                for i,(base,target,h) in enumerate(queries):
                    q=base.copy();answer=target
                    if mode=='noise10':q[rng.choice(w,w//10,replace=False)]*=-1
                    elif mode=='ambiguous':q=base+queries[(i+1)%len(queries)][0];answer=None
                    t=time.perf_counter();a=dense.full(q);times['full'].append(time.perf_counter()-t);t=time.perf_counter();b=dense.packed(q);times['packed'].append(time.perf_counter()-t);t=time.perf_counter();c=solver.solve(q);times['stream'].append(time.perf_counter()-t);assert a==b==c;b=b[0];work.append(1.0)
                    if b is None:refused+=1
                    elif b==answer:correct+=1
                    else:wrong+=1
                med={k:statistics.median(v) for k,v in times.items()};results.append(dict(names=size,width=w,mode=mode,correct=correct,wrong=wrong,refused=refused,exact=True,median_work=statistics.median(work),times=med,ratio=med['full']/med['stream'],hypotheses=solver.pairs,packed_codebook_bytes=dense.pA.nbytes+dense.pB.nbytes,dense_codebook_bytes=dense.A.nbytes+dense.B.nbytes,stream_codebook_bytes=solver.bytes,materialized_dense_score_bytes=4*solver.pairs,packed_score_bytes=0,stream_vs_packed=med['packed']/med['stream'],build_seconds=build,comparison_build_seconds=build_ref));print(seed,size,w,mode,results[-1],flush=True)
    assert start==(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));gate=all(r['ratio']>=1.2 and not r['wrong'] for r in results if r['names']==128);return dict(seed=seed,physical_ticks=0,rows=results,gate=gate)
def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
    runtime=runtime_package_sha256(Path(__file__).resolve().parents[3]);assert runtime==('87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71',233)
    torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    core=Flat(a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:r=run(core,a.seed);a.out.write_text(json.dumps(dict(scope='P200_streamed_factor_search',runtime=runtime,assets=ASSETS,seeds={str(a.seed):r}),indent=2,sort_keys=True,allow_nan=False)+'\n')
    finally:core.close()
if __name__=='__main__':main()
