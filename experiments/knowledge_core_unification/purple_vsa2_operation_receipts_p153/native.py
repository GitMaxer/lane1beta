import argparse,json,random
from hashlib import sha256
from pathlib import Path
import numpy as np
from .transaction import Op,transact
from ..purple_vsa2_transactional_p152.snapshot import Snapshot
from ..purple_vsa2_source_plan_p146.fixture import high_fixture
from ..purple_vsa2_alias_common_hkb_p140.fixture import fixture
from ..purple_vsa2_domain_alias_p139.alias import Aware,read_alias
from ..purple_vsa2_stable_sense_pages_p134.stable import Stable
from ..purple_vsa2_stable_sense_pages_p134.native import WORDS,DOMAINS
from ..purple_vsa2_context_sense_p124.sense import Evidence
from ..purple_vsa2_compositional_source_p113.native import capture
from ..purple_vsa2_compositional_source_p113.composition import Observation,segments
from ..hmce.vsa2_projector.scoped_orientation_bank import ContextReceipt
from ..hmce.vsa2_projector.role_orientation import ASSETS
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
SEEDS=(10631,10637)
def run(core,seed):
    start=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));denied=[];checks=[]
    def row(a,b,mid,suff):
        _,v,sp,h=capture(core,a,b,mid,suff);return (v,sp,ContextReceipt.from_observation('plain',h,v,sp),h)
    def verify(X,lanes,M,A,stock,rows):
        g,l,d,s,j=lanes;aware=Aware(stock,A);pins=(g.digest,l.digest,d.digest,s.digest,j.digest,aware.pin)
        assert X.plan.aware.base.pin==stock.pin;ref=[read_alias(g,l,d,s,j,aware,v,sp,r,expected_source=h,expected_pins=pins) for v,sp,r,h in rows]
        got=X.read(rows,expected_current=X.pin)[0];assert got==ref;assert all(not q.execution_permitted and not q.fact_authority for q in got);checks.append(len(got));return got
    def reject(name,X,ops,rows,pin=None):
        before=X.read(rows,expected_current=X.pin)[0]
        try:transact(X,ops,expected_current=X.pin if pin is None else pin)
        except (ValueError,TypeError):denied.append(name)
        else:raise AssertionError(name)
        assert X.read(rows,expected_current=X.pin)[0]==before
    G,L,D,S,M,J,A=fixture(core);lanes=(G,L,D,S,J);stock=Stable.compile(M,512,seed);X=Snapshot.create(lanes,M,A,512,seed)
    rows=[row('Maximilian','Annalise','phoned',' by phone.'),row('Maximilian','Annalise','called',' by phone.')]
    ref=verify(X,lanes,M,A,stock,rows);w=next(r for r in A.rows if r.group=='alias-0-0');op=Op('alias','revoke',A.digest,w.group,w.revision);Y=transact(X,(op,),expected_current=X.pin);A2=A.revoke(w.group,w.revision,expected_digest=A.digest)
    got=verify(Y,lanes,M,A2,stock,rows);assert ref[0].status=='candidate_only' and got[0].status!='candidate_only' and ref[1]==got[1]
    reject('stale_snapshot',Y,(op,),rows,X.pin);reject('stale_lane',Y,(op,),rows)
    reject('retired_alias',Y,(Op('alias','write',A2.digest,w,None),),rows)
    G,L,D,S,J,Aware0=high_fixture(core,seed);M=Aware0.memory;A=Aware0.aliases;lanes=(G,L,D,S,J);stock=Stable.compile(M,512,seed);X=Snapshot.create(lanes,M,A,512,seed)
    rows=[row('Talia','Witness',word,mark+'.') for word in WORDS for mark in DOMAINS.values()]+[row('Talia','Witness','described',DOMAINS['d0']+'.')]
    ref=verify(X,lanes,M,A,stock,rows)
    # Construct planned valid operation receipts using current independent lane digests; only replay commits snapshot.
    ops=[];M1=M;L1=L
    for i,(a,b) in enumerate((('Ruth','Tomas'),('Iona','Valentin'))):
        _,v,sp,h=capture(core,a,b,'described','.');w=Observation(h,f'p153-lex-{i}','predicate',segments(v,sp)[1],'described')
        ops.append(Op('lexical','write',L1.digest,w));L1=L1.write(w,expected_digest=L1.digest)
        _,v,sp,h=capture(core,a,b,'described',DOMAINS['d0']+'.');w=Evidence(h,f'p153-sense-{i}','described','d0','sense-new-d0')
        ops.append(Op('sense','write',M1.digest,w));M1=M1.write(w,expected_digest=M1.digest)
    # Entire intended operation list followed by a duplicate cross-lane source, or stale revision, must not partially commit.
    bad=Evidence(L1.rows[0].source,'p153-cross-lane','described','d0','bad');reject('cross_lane_after_valid_ops',X,tuple(ops)+(Op('sense','write',M1.digest,bad),),rows)
    reject('mid_transaction_stale_lane',X,tuple(ops[:2])+(Op('lexical','write',L.digest,ops[2].value),),rows)
    reject('empty_transaction',X,(),rows)
    Y=transact(X,tuple(ops),expected_current=X.pin);lanes=(G,L1,D,S,J);stock1=Stable.compile(M1,512,seed,False,stock);after=verify(Y,lanes,M1,A,stock1,rows);assert after[:-1]==ref[:-1] and after[-1].status=='candidate_only'
    row0=next(r for r in M1.rows if r.lexical=='described');bad_revision=Evidence(row0.source,row0.group,row0.lexical,row0.domain,'other',row0.revision)
    reject('revision_rollback',Y,(Op('sense','write',M1.digest,bad_revision,row0.revision),),rows)
    q=Evidence(capture(core,'Una','Viktor','described',DOMAINS['d0']+'.')[-1],'p153-conflict','described','d0','other');M2=M1.write(q,expected_digest=M1.digest);Z=transact(Y,(Op('sense','write',M1.digest,q),),expected_current=Y.pin);stock2=Stable.compile(M2,512,seed,False,stock1);out=verify(Z,lanes,M2,A,stock2,rows);assert out[-1].status=='conflict' and out[:-1]==after[:-1]
    M3=M2.revoke(q.source,q.revision,expected_digest=M2.digest);Q=transact(Z,(Op('sense','revoke',M2.digest,q.source,q.revision),),expected_current=Z.pin);stock3=Stable.compile(M3,512,seed,False,stock2);assert verify(Q,lanes,M3,A,stock3,rows)==after
    reject('retired_sense',Q,(Op('sense','write',M3.digest,q),),rows)
    assert start==(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));return dict(seed=seed,physical_ticks=0,parity_reads=sum(checks),denials=denied,atomic=True,gate=len(denied)==8)
def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
    runtime=runtime_package_sha256(Path(__file__).resolve().parents[3]);assert runtime==('87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71',233)
    torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    core=Flat(a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:r=run(core,a.seed);a.out.write_text(json.dumps(dict(scope='P153_operation_receipts',runtime=runtime,assets=ASSETS,seeds={str(a.seed):r}),indent=2,sort_keys=True)+'\n')
    finally:core.close()
if __name__=='__main__':main()
