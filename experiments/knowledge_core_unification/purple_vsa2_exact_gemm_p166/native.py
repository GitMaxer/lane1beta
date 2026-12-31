import argparse,json,random,time
from hashlib import sha256
from pathlib import Path
import numpy as np
from ..purple_vsa2_joint_demix_p161.demix import demix,Transient
from .fast import Fast
from ..purple_vsa2_parallel_cancel_p163.parallel import peel
import statistics
from ..purple_vsa2_adaptive_width_p159.adaptive import allocation,fixed_eval
from ..purple_vsa2_source_plan_p146.fixture import high_fixture
from ..purple_vsa2_stable_sense_pages_p134.native import WORDS,DOMAINS
from ..purple_vsa2_stable_sense_pages_p134.stable import Stable
from ..purple_vsa2_context_sense_p124.sense import Evidence
from ..purple_vsa2_compositional_source_p113.native import capture
from ..purple_vsa2_compositional_source_p113.composition import Observation,segments
from ..purple_vsa2_source_plan_p146.plan import Plan
from ..purple_vsa2_batched_source_p148.batch import Batch
from ..purple_vsa2_packed_global_p147.packed import Codes
from ..purple_vsa2_domain_alias_p139.alias import Aware
from ..hmce.vsa2_projector.scoped_orientation_bank import ContextReceipt
from ..hmce.vsa2_projector.role_orientation import ASSETS
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
SEEDS=(10741,10747)
EXTRA=tuple(('described explained compared counted calculated estimated classified divided assembled repaired replaced removed inserted joined separated combined ordered sorted arranged packed unpacked washed cleaned painted printed copied folded stretched compressed measured weighed balanced lifted dropped placed stored retrieved received delivered sent collected gathered shared distributed borrowed returned purchased sold traded offered requested refused granted denied allowed prohibited promised suggested recommended advised praised criticized questioned challenged examined reviewed inspected evaluated assessed analyzed studied investigated explored discovered invented designed constructed adapted modified transformed organized planned scheduled').split())
ALL=tuple(dict.fromkeys(WORDS+EXTRA));assert len(ALL)>=128;ALL=ALL[:128]
def run(core,seed):
    from ..purple_vsa2_domain_alias_p139.alias import AliasMemory
    G,L,D,S,J,a=high_fixture(core,seed);M=a.memory;stock=a.base;prior={};history={};last=48;results=[];start=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))
    for load in (48,80,128):
        for i,word in enumerate(ALL[last:load],last):
            for j,(a,b) in enumerate((("Mara","Ellis"),("Niko","Jules"))):
                _,v,sp,h=capture(core,a,b,word,'.');L=L.write(Observation(h,f'p166-lex-{i}-{j}','predicate',segments(v,sp)[1],word),expected_digest=L.digest)
            for d,mark in DOMAINS.items():
                for j,(a,b) in enumerate((("Zara","Otto"),("Ari","Cora"))):
                    _,v,sp,h=capture(core,a,b,word,mark+'.');M=M.write(Evidence(h,f'p166-sense-{i}-{d}-{j}',word,d,f'sense-{i}-{d}'),expected_digest=M.digest)
        if load!=48:stock=Stable.compile(M,512,seed,False,stock)
        y=fixed_eval(stock);rows=[];keys=[]
        for word in ALL[:load]:
            for d,mark in DOMAINS.items():
                for mid in (word,'was '+word+' by'):
                    _,v,sp,h=capture(core,'Maximilian','Annalise',mid,mark+'.');rows.append((v,sp,ContextReceipt.from_observation('plain',h,v,sp),h));keys.append((word,d))
        for word in ALL[:8]:
            for suffix,scope,foreign in ((' on the moon.','plain',False),(' by phone.','reported',False),(' by phone.','plain',True),(' by phone and in court.','plain',False)):
                _,v,sp,h=capture(core,'Maximilian','Annalise',word,suffix);rows.append((v,sp,ContextReceipt.from_observation(scope,h,v,sp),'0'*64 if foreign else h));keys.append(None)
        def plan(a):
            aware=Aware(a,AliasMemory());pins=(G.digest,L.digest,D.digest,S.digest,J.digest,aware.pin);P=Plan(G,L,D,S,J,aware,pins)
            return P, pins
        P,pins=plan(stock);base=Batch(P,Codes(stock,True)).read(rows,expected_pins=pins,expected_plan=P.digest,expected_code=Codes(stock,True).pin)[0]
        assert all((q.status=='candidate_only')==bool(k and y[k]) for q,k in zip(base,keys))
        for w in (256,512):
            B=Stable(M,w,seed,False,stock.layout);C=Codes(B,True);F=Fast(C);kk=sorted(B._index)+[('unknown','d0')];direct=C.read_batch(kk,expected_page=B.pin,expected_code=C.pin);fast=F.read_batch(kk,expected_page=B.pin,expected_code=F.pin);assert direct==fast
            # Compare scalar stable reader independently, including exact tie decision.
            assert all(B.read(*k)==direct[0][i] for i,k in enumerate(kk[::17]) for i in [kk.index(k)])
            z,met=peel(C,kk,expected_page=B.pin,expected_code=C.pin);zz,met2=peel(F,kk,expected_page=B.pin,expected_code=F.pin);assert z==zz and met==met2
            times={k:[] for k in ('int_direct','float_direct','int_peel','float_peel')};rng=random.Random(seed)
            for _ in range(3):
                order=list(times);rng.shuffle(order)
                for mode in order:
                    t=time.perf_counter();code=C if mode.startswith('int') else F
                    if mode.endswith('direct'):got=code.read_batch(kk,expected_page=B.pin,expected_code=code.pin);assert got==direct
                    else:got,_=peel(code,kk,expected_page=B.pin,expected_code=code.pin);assert got==z
                    times[mode].append(time.perf_counter()-t)
            med={k:statistics.median(v) for k,v in times.items()};results.append(dict(load=load,width=w,keys=len(kk)-1,global_scores=sum(len(v) for v in direct[1] if v is not None),parity=True,times=med,direct_ratio=med['int_direct']/med['float_direct'],peel_ratio=med['int_peel']/med['float_peel'],float_matrix_bytes=w*len(B.labels)*4,score_matrix_bytes=(len(kk)-1)*len(B.labels)*4));print(seed,load,w,results[-1],flush=True)
        last=load
    assert start==(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));r=[q for q in results if q['load']==128];gate=all(q['direct_ratio']>=2 for q in r);return dict(seed=seed,physical_ticks=0,rows=results,gate=gate)
def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
    runtime=runtime_package_sha256(Path(__file__).resolve().parents[3]);assert runtime==('87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71',233)
    torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    core=Flat(a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:r=run(core,a.seed);a.out.write_text(json.dumps(dict(scope='P166_exact_gemm',runtime=runtime,assets=ASSETS,seeds={str(a.seed):r}),indent=2,sort_keys=True)+'\n')
    finally:core.close()
if __name__=='__main__':main()
