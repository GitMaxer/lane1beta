import argparse,json,random,time
from hashlib import sha256
from pathlib import Path
import numpy as np
from .wire import dump,restore,canon
from ..purple_vsa2_transactional_p152.snapshot import Snapshot
from ..purple_vsa2_operation_receipts_p153.transaction import Op,transact
from ..purple_vsa2_source_plan_p146.fixture import high_fixture
from ..purple_vsa2_alias_common_hkb_p140.fixture import fixture
from ..purple_vsa2_stable_sense_pages_p134.native import WORDS,DOMAINS
from ..purple_vsa2_context_sense_p124.sense import Evidence
from ..purple_vsa2_compositional_source_p113.native import capture
from ..purple_vsa2_compositional_source_p113.composition import Observation,segments,Pair,fit
from ..hmce.vsa2_projector.scoped_orientation_bank import ContextReceipt
from ..hmce.vsa2_projector.role_orientation import ASSETS
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
SEEDS=(10653,10657)
def run(core,seed):
    start=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));results=[];denied=[]
    def row(a,b,mid,suff):
        _,v,sp,h=capture(core,a,b,mid,suff);return (v,sp,ContextReceipt.from_observation('plain',h,v,sp),h)
    def verify(name,X,rows):
        G=X.plan.grammar;t=time.perf_counter();blob=dump(X);serialize=time.perf_counter()-t
        h=sha256(blob).hexdigest();t=time.perf_counter();Y=restore(blob,G,expected_blob=h,expected_snapshot=X.pin);cold=time.perf_counter()-t
        assert Y.pin==X.pin and Y.plan.pins==X.plan.pins and Y.batch.code.code_blob==X.batch.code.code_blob
        assert [p.vector_blob for p in Y.plan.aware.base.pages]==[p.vector_blob for p in X.plan.aware.base.pages]
        assert X.read(rows,expected_current=X.pin)==Y.read(rows,expected_current=Y.pin)
        results.append(dict(panel=name,revision=X.revision,rows=len(rows),blob_bytes=len(blob),sha256=h,pin=X.pin,serialize_s=serialize,cold_s=cold,parity=True));return Y,blob
    def reject(name,blob,G,expected_blob,expected_snapshot):
        try:restore(blob,G,expected_blob=expected_blob,expected_snapshot=expected_snapshot)
        except (ValueError,TypeError,KeyError):denied.append(name)
        else:raise AssertionError(name)
    G,L,D,S,M,J,A=fixture(core);X=Snapshot.create((G,L,D,S,J),M,A,512,seed);rows=[row('Maximilian','Annalise','phoned',' by phone.'),row('Maximilian','Annalise','called',' by phone.')]
    _,old_blob=verify('alias-initial',X,rows);w=next(r for r in A.rows if r.group=='alias-0-0');Y=transact(X,(Op('alias','revoke',A.digest,w.group,w.revision),),expected_current=X.pin);Z,blob=verify('alias-revoked',Y,rows)
    h=sha256(blob).hexdigest();reject('corrupt',blob[:-1]+b'!',G,h,Y.pin);reject('stale_snapshot',old_blob,G,sha256(old_blob).hexdigest(),Y.pin)
    o=json.loads(blob);o['alias']['retired']=[];bad=canon(o);reject('rehash_omitted_tombstone',bad,G,sha256(bad).hexdigest(),Y.pin)
    dup=b'{"version":1,'+blob[1:];reject('duplicate_key',dup,G,sha256(dup).hexdigest(),Y.pin)
    o=json.loads(blob);o['revision']=True;bad=canon(o);reject('bad_revision_type',bad,G,sha256(bad).hexdigest(),Y.pin)
    foreign_pairs=[]
    for i,(a,b,verb) in enumerate((('Ruth','Tomas','helped'),('Iona','Valentin','greeted'))):
        _,v,sp,h=capture(core,a,b,verb,'.');_,w,t,k=capture(core,b,a,'was '+verb+' by','.')
        foreign_pairs.append(Pair('foreign-pair-'+str(i),h,k,segments(v,sp)[1],segments(w,t)[1],0,1))
    oldG=fit(foreign_pairs);G,L,D,S,J,Aware0=high_fixture(core,seed);assert oldG.digest!=G.digest;M=Aware0.memory;A=Aware0.aliases;X=Snapshot.create((G,L,D,S,J),M,A,512,seed)
    rows=[row('Talia','Witness',word,mark+'.') for word in WORDS for mark in DOMAINS.values()]+[row('Talia','Witness','described',DOMAINS['d0']+'.')]
    _,blob=verify('high-load-initial',X,rows);reject('foreign_grammar',blob,oldG,sha256(blob).hexdigest(),X.pin)
    ops=[];M1=M;L1=L
    for i,(a,b) in enumerate((('Ruth','Tomas'),('Iona','Valentin'))):
        _,v,sp,h=capture(core,a,b,'described','.');w=Observation(h,f'p156-lex-{i}','predicate',segments(v,sp)[1],'described');ops.append(Op('lexical','write',L1.digest,w));L1=L1.write(w,expected_digest=L1.digest)
        _,v,sp,h=capture(core,a,b,'described',DOMAINS['d0']+'.');w=Evidence(h,f'p156-sense-{i}','described','d0','sense-new-d0');ops.append(Op('sense','write',M1.digest,w));M1=M1.write(w,expected_digest=M1.digest)
    Y=transact(X,tuple(ops),expected_current=X.pin);Z,blob=verify('appended',Y,rows);assert len(Y.plan.aware.base.layout)>len(X.plan.aware.base.layout)
    # Continue same committed operation after independent cold restore. Byte-identical durable state.
    q=Evidence(capture(core,'Una','Viktor','described',DOMAINS['d0']+'.')[-1],'p156-conflict','described','d0','other');op=Op('sense','write',M1.digest,q)
    U=transact(Y,(op,),expected_current=Y.pin);V=transact(Z,(op,),expected_current=Z.pin);assert dump(U)==dump(V) and U.pin==V.pin
    V,_=verify('conflict',U,rows);M2=U.plan.aware.memory;op=Op('sense','revoke',M2.digest,q.source,q.revision)
    U2=transact(U,(op,),expected_current=U.pin);V2=transact(V,(op,),expected_current=V.pin);assert dump(U2)==dump(V2) and U2.pin==V2.pin;verify('conflict-revoked',U2,rows)
    assert start==(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));return dict(seed=seed,physical_ticks=0,rows=results,denials=denied,continuation_exact=True,gate=len(denied)==6)
def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
    runtime=runtime_package_sha256(Path(__file__).resolve().parents[3]);assert runtime==('87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71',233)
    torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    core=Flat(a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:r=run(core,a.seed);a.out.write_text(json.dumps(dict(scope='P156_snapshot_wire',runtime=runtime,assets=ASSETS,seeds={str(a.seed):r}),indent=2,sort_keys=True)+'\n')
    finally:core.close()
if __name__=='__main__':main()
