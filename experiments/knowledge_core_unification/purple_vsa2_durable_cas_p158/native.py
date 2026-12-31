import argparse,json,random,tempfile,threading
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import numpy as np
from .store import Store
from ..purple_vsa2_transactional_p152.snapshot import Snapshot
from ..purple_vsa2_operation_receipts_p153.transaction import Op,transact
from ..purple_vsa2_snapshot_wire_p156.wire import dump
from ..purple_vsa2_source_plan_p146.fixture import high_fixture
from ..purple_vsa2_stable_sense_pages_p134.native import WORDS,DOMAINS
from ..purple_vsa2_context_sense_p124.sense import Evidence
from ..purple_vsa2_compositional_source_p113.native import capture
from ..hmce.vsa2_projector.scoped_orientation_bank import ContextReceipt
from ..hmce.vsa2_projector.role_orientation import ASSETS
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
SEEDS=(10669,10671)
def run(core,seed):
    start=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));G,L,D,S,J,a=high_fixture(core,seed);M=a.memory;X=Snapshot.create((G,L,D,S,J),M,a.aliases,512,seed)
    rows=[]
    for word in WORDS:
        for mark in DOMAINS.values():
            _,v,sp,h=capture(core,'Talia','Witness',word,mark+'.');rows.append((v,sp,ContextReceipt.from_observation('plain',h,v,sp),h))
    q=[]
    for i,word in enumerate((WORDS[0],WORDS[17])):
        domain='d'+str(i);q.append(Evidence(capture(core,'Una','Viktor',word,DOMAINS[domain]+'.')[-1],f'p158-writer-{i}',word,domain,'other'))
    ops=[(Op('sense','write',M.digest,r),) for r in q];barrier=threading.Barrier(2);denials=[]
    with tempfile.TemporaryDirectory(prefix='p158-') as tmp:
        store=Store(tmp,G);store.initialize(X);assert dump(store.current(expected_current=X.pin))==dump(X)
        def writer(i):
            barrier.wait()
            try:return i,store.commit(ops[i],expected_current=X.pin)
            except ValueError:return i,None
        with ThreadPoolExecutor(max_workers=2) as pool:out=list(pool.map(writer,range(2)))
        success=[(i,r) for i,r in out if r is not None];assert len(success)==1;winner,Y=success[0];loser=1-winner
        ref=transact(X,ops[winner],expected_current=X.pin);assert dump(ref)==dump(Y);assert ref.read(rows,expected_current=ref.pin)==Y.read(rows,expected_current=Y.pin)
        try:store.current(expected_current=X.pin)
        except ValueError:denials.append('stale_reader')
        else:raise AssertionError('stale read')
        try:store.commit(ops[loser],expected_current=Y.pin)
        except ValueError:denials.append('stale_lane_retry')
        else:raise AssertionError('stale retry')
        MM=Y.plan.aware.memory;fresh=(Op('sense','write',MM.digest,q[loser]),);Z=store.commit(fresh,expected_current=Y.pin);ref=transact(Y,fresh,expected_current=Y.pin);assert dump(ref)==dump(Z)
        op=(Op('sense','revoke',Z.plan.aware.memory.digest,q[winner].source,q[winner].revision),);target=transact(Z,op,expected_current=Z.pin)
        try:store.commit(op,expected_current=Z.pin,fail_after_blob=True)
        except RuntimeError:denials.append('pre_head_failure')
        else:raise AssertionError('fault')
        cold=Store(tmp,G);assert dump(cold.current(expected_current=Z.pin))==dump(Z)
        assert cold.current(expected_current=Z.pin).read(rows,expected_current=Z.pin)==Z.read(rows,expected_current=Z.pin)
        W=cold.commit(op,expected_current=Z.pin);assert dump(W)==dump(target);assert W.read(rows,expected_current=W.pin)==target.read(rows,expected_current=target.pin)
        assert dump(Store(tmp,G).current(expected_current=W.pin))==dump(W)
        blobs=len(list(Path(tmp).glob('blob-*.json')));assert blobs==4
        # All previous immutable blob bytes remain, even though only one current head exists.
        for R in (X,Y,Z,W):assert (Path(tmp)/('blob-'+sha256(dump(R)).hexdigest()+'.json')).read_bytes()==dump(R)
    assert start==(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));return dict(seed=seed,physical_ticks=0,winner=winner,successful_race_writes=1,denials=denials,parity_reads=3*len(rows),durable_blobs=blobs,gate=True)
def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
    runtime=runtime_package_sha256(Path(__file__).resolve().parents[3]);assert runtime==('87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71',233)
    torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    core=Flat(a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:r=run(core,a.seed);a.out.write_text(json.dumps(dict(scope='P158_durable_cas',runtime=runtime,assets=ASSETS,seeds={str(a.seed):r}),indent=2,sort_keys=True)+'\n')
    finally:core.close()
if __name__=='__main__':main()
