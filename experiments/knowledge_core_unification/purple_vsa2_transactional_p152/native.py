import argparse,json,random,time
from hashlib import sha256
from pathlib import Path
import numpy as np
from .snapshot import Snapshot
from ..purple_vsa2_source_plan_p146.fixture import high_fixture
from ..purple_vsa2_alias_common_hkb_p140.fixture import fixture
from ..purple_vsa2_domain_alias_p139.alias import Aware,read_alias
from ..purple_vsa2_domain_alias_p139.native import ALIASES
from ..purple_vsa2_stable_sense_pages_p134.stable import Stable
from ..purple_vsa2_stable_sense_pages_p134.native import WORDS,DOMAINS
from ..purple_vsa2_packed_global_p147.packed import Codes
from ..purple_vsa2_context_sense_p124.native import DOMAINS as A_DOMAINS
from ..purple_vsa2_context_sense_p124.sense import Evidence
from ..purple_vsa2_compositional_source_p113.native import capture,SCOPES
from ..purple_vsa2_compositional_source_p113.composition import Observation,segments
from ..hmce.vsa2_projector.scoped_orientation_bank import ContextReceipt
from ..hmce.vsa2_projector.role_orientation import ASSETS
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
SEEDS=(10619,10627)
def run(core,seed):
    start=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));results=[]
    def row(a,b,mid,suff,scope='plain',foreign=False):
        _,v,sp,h=capture(core,a,b,mid,suff);return (v,sp,ContextReceipt.from_observation(scope,h,v,sp),'0'*64 if foreign else h)
    def verify(name,X,lanes,m,alias,stock,rows):
        g,l,d,s,j=lanes;A=Aware(stock,alias);pins=(g.digest,l.digest,d.digest,s.digest,j.digest,A.pin);C=Codes(stock,True)
        assert X.plan.aware.base.pin==stock.pin and X.batch.code.code_blob==C.code_blob and X.batch.code.pin==C.pin
        t=time.perf_counter();expected=[read_alias(g,l,d,s,j,A,v,sp,r,expected_source=h,expected_pins=pins) for v,sp,r,h in rows];t0=time.perf_counter()-t
        t=time.perf_counter();got,n=X.read(rows,expected_current=X.pin);t1=time.perf_counter()-t;assert got==expected
        assert all(q.status=='stale_lane' for q in X.read(rows,expected_current='unknown')[0]);assert all(not q.execution_permitted and not q.fact_authority for q in got)
        results.append(dict(panel=name,revision=X.revision,rows=len(rows),numeric=n,candidate=sum(q.status=='candidate_only' for q in got),status={s:sum(q.status==s for q in got) for s in sorted({q.status for q in got})},scalar_s=t0,batch_s=t1,pin=X.pin,parity=True))
        print(seed,name,X.revision,results[-1]['status'],t0,t1,flush=True)
        return tuple(got)
    G,L,D,S,M,J,A=fixture(core);lanes=(G,L,D,S,J);stock=Stable.compile(M,512,seed);X=Snapshot.create(lanes,M,A,512,seed);rows=[]
    for surface,canonical,d,sense,wrong in ALIASES:
        for mid in (surface,'was '+surface+' by'):
            for k,suff in SCOPES.items():
                rows.append(row('Maximilian','Annalise',mid,A_DOMAINS[d][1]+suff,k));rows.append(row('Maximilian','Annalise',mid,A_DOMAINS[wrong][0]+suff,k))
    rows += [row('Maximilian','Annalise','phoned',' by phone.',foreign=True),row('Maximilian','Annalise','phoned',' by phone.','imagined'),row('Maximilian','Annalise','phoned',' by phone.'),row('Maximilian','Annalise','called',' by phone.')]
    prior=verify('alias',X,lanes,M,A,stock,rows);w=next(r for r in A.rows if r.group=='alias-0-0');A2=A.revoke(w.group,w.revision,expected_digest=A.digest)
    Y=X.advance(lanes,M,A2,expected_current=X.pin);assert Y.parent==X.pin;got=verify('alias-revoke',Y,lanes,M,A2,stock,rows);assert prior[-2].status=='candidate_only' and got[-2].status!='candidate_only' and got[-1]==prior[-1];assert tuple(X.read(rows,expected_current=X.pin)[0])==prior
    try:Y.advance(lanes,M,A,expected_current=Y.pin)
    except ValueError:pass
    else:raise AssertionError('tombstone rollback accepted')
    G,L,D,S,J,Aware0=high_fixture(core,seed);lanes=(G,L,D,S,J);stock=Aware0.base;M=stock.memory;A=Aware0.aliases
    # Initial snapshot uses same existing append-only layout by passing prior full stable pages only? Snapshot cold layout differs if lexical order vs progressive layout. Compare identical cold layout, then lifecycle.
    stock=Stable.compile(M,512,seed);X=Snapshot.create(lanes,M,A,512,seed)
    rows=[row('Talia','Witness',mid,mark+'.') for word in WORDS for mark in DOMAINS.values() for mid in (word,'was '+word+' by')]
    rows += [row('Talia','Witness','called',' on the moon.'),row('Talia','Witness','called',' by phone.',foreign=True),row('Talia','Witness','described',DOMAINS['d0']+'.')]
    orig=verify('high-load',X,lanes,M,A,stock,rows)
    q=Evidence(capture(core,'Una','Viktor',WORDS[0],DOMAINS['d0']+'.')[-1],'p152-conflict',WORDS[0],'d0','another-sense');M2=M.write(q,expected_digest=M.digest);stock2=Stable.compile(M2,512,seed,False,stock)
    Y=X.advance(lanes,M2,A,expected_current=X.pin);verify('conflict',Y,lanes,M2,A,stock2,rows)
    M3=M2.revoke(q.source,q.revision,expected_digest=M2.digest);stock3=Stable.compile(M3,512,seed,False,stock2);Z=Y.advance(lanes,M3,A,expected_current=Y.pin);assert verify('revoke',Z,lanes,M3,A,stock3,rows)==orig
    try:Z.advance(lanes,M3,A,expected_current=Y.pin)
    except ValueError:pass
    else:raise AssertionError('stale parent accepted')
    # Invalid cross-lane duplicate source: use actual existing lexical source as sense receipt. No partial new state.
    w=L.rows[0];bad=Evidence(w.source,'p152-invalid',WORDS[0],'d0','bad');Mbad=M3.write(bad,expected_digest=M3.digest)
    try:Z.advance(lanes,Mbad,A,expected_current=Z.pin)
    except ValueError:pass
    else:raise AssertionError('cross-lane reuse accepted')
    assert tuple(Z.read(rows,expected_current=Z.pin)[0])==orig
    for i,(a,b) in enumerate((('Ruth','Tomas'),('Iona','Valentin'))):
        _,v,sp,h=capture(core,a,b,'described','.');L=L.write(Observation(h,f'p152-lex-{i}','predicate',segments(v,sp)[1],'described'),expected_digest=L.digest)
        _,v,sp,h=capture(core,a,b,'described',DOMAINS['d0']+'.');M3=M3.write(Evidence(h,f'p152-sense-{i}','described','d0','sense-new-d0'),expected_digest=M3.digest)
    lanes=(G,L,D,S,J);stock4=Stable.compile(M3,512,seed,False,stock3);Q=Z.advance(lanes,M3,A,expected_current=Z.pin);v=verify('append',Q,lanes,M3,A,stock4,rows);assert v[-1].status=='candidate_only' and orig[-1].status!='candidate_only';assert v[:-1]==orig[:-1]
    assert start==(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));return dict(seed=seed,physical_ticks=0,rows=results,rollback=True,stale=True,retirement=True,gate=True)
def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
    runtime=runtime_package_sha256(Path(__file__).resolve().parents[3]);assert runtime==('87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71',233)
    torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    core=Flat(a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:r=run(core,a.seed);a.out.write_text(json.dumps(dict(scope='P152_transactional_source_sense',runtime=runtime,assets=ASSETS,seeds={str(a.seed):r}),indent=2,sort_keys=True)+'\n')
    finally:core.close()
if __name__=='__main__':main()
