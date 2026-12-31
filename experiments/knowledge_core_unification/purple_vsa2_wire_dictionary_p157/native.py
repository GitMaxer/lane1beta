import argparse,json,random,time,statistics,zlib,struct
from hashlib import sha256
from pathlib import Path
import numpy as np
from .codec import encode,decode,zip_bound,MAGIC,HDR
from ..purple_vsa2_snapshot_wire_p156.wire import dump,restore,canon
from ..purple_vsa2_transactional_p152.snapshot import Snapshot
from ..purple_vsa2_operation_receipts_p153.transaction import Op,transact
from ..purple_vsa2_source_plan_p146.fixture import high_fixture
from ..purple_vsa2_alias_common_hkb_p140.fixture import fixture
from ..purple_vsa2_stable_sense_pages_p134.native import WORDS,DOMAINS
from ..purple_vsa2_context_sense_p124.sense import Evidence
from ..purple_vsa2_compositional_source_p113.native import capture
from ..purple_vsa2_compositional_source_p113.composition import Observation,segments
from ..hmce.vsa2_projector.scoped_orientation_bank import ContextReceipt
from ..hmce.vsa2_projector.role_orientation import ASSETS
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
SEEDS=(10663,10667)
def run(core,seed):
    start=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));results=[];denied=[]
    def row(a,b,mid,suff):
        _,v,sp,h=capture(core,a,b,mid,suff);return (v,sp,ContextReceipt.from_observation('plain',h,v,sp),h)
    def verify(name,X,rows):
        blob=dump(X);ref=X.read(rows,expected_current=X.pin);packed=encode(blob);a=zlib.compress(blob,9);b=zlib.compress(packed,9)
        assert decode(packed)==blob and zip_bound(a)==blob and decode(zip_bound(b))==blob
        Y=restore(decode(zip_bound(b)),X.plan.grammar,expected_blob=sha256(blob).hexdigest(),expected_snapshot=X.pin);assert Y.read(rows,expected_current=Y.pin)==ref
        times={k:[] for k in ('json_zip','dict_zip','json_unzip','dict_unzip')};rng=random.Random(seed)
        for _ in range(3):
            modes=list(times);rng.shuffle(modes)
            for k in modes:
                t=time.perf_counter()
                if k=='json_zip':assert zlib.compress(blob,9)==a
                elif k=='dict_zip':assert zlib.compress(encode(blob),9)==b
                elif k=='json_unzip':assert zip_bound(a)==blob
                else:assert decode(zip_bound(b))==blob
                times[k].append(time.perf_counter()-t)
        n,c=HDR.unpack_from(packed,len(MAGIC));results.append(dict(panel=name,rows=len(rows),points=c,raw_json=len(blob),raw_dict=len(packed),zip_json=len(a),zip_dict=len(b),times={k:statistics.median(v) for k,v in times.items()},parity=True,gate=len(b)<=.9*len(a)))
        print(seed,name,results[-1],flush=True);return packed,b
    G,L,D,S,M,J,A=fixture(core);X=Snapshot.create((G,L,D,S,J),M,A,512,seed);rows=[row('Maximilian','Annalise','phoned',' by phone.'),row('Maximilian','Annalise','called',' by phone.')];verify('alias',X,rows)
    G,L,D,S,J,Aware0=high_fixture(core,seed);M=Aware0.memory;A=Aware0.aliases;X=Snapshot.create((G,L,D,S,J),M,A,512,seed);rows=[row('Talia','Witness',word,mark+'.') for word in WORDS for mark in DOMAINS.values()]+[row('Talia','Witness','described',DOMAINS['d0']+'.')];verify('high-load',X,rows)
    ops=[];M1=M;L1=L
    for i,(a,b) in enumerate((('Ruth','Tomas'),('Iona','Valentin'))):
        _,v,sp,h=capture(core,a,b,'described','.');w=Observation(h,f'p157-lex-{i}','predicate',segments(v,sp)[1],'described');ops.append(Op('lexical','write',L1.digest,w));L1=L1.write(w,expected_digest=L1.digest)
        _,v,sp,h=capture(core,a,b,'described',DOMAINS['d0']+'.');w=Evidence(h,f'p157-sense-{i}','described','d0','sense-new-d0');ops.append(Op('sense','write',M1.digest,w));M1=M1.write(w,expected_digest=M1.digest)
    Y=transact(X,tuple(ops),expected_current=X.pin);packed,b=verify('append',Y,rows)
    def reject(name,fn):
        try:fn()
        except (ValueError,zlib.error):denied.append(name)
        else:raise AssertionError(name)
    reject('truncated',lambda:decode(packed[:-1]));reject('trailing',lambda:decode(packed+b'x'));reject('trailing_zip',lambda:zip_bound(b+b'x'))
    n,c=HDR.unpack_from(packed,len(MAGIC));off=len(MAGIC)+HDR.size;o=json.loads(packed[off:off+n]);o['lanes'][0]['rows'][0][3][0]=c;meta=canon(o);bad=MAGIC+HDR.pack(len(meta),c)+meta+packed[off+n:];reject('foreign_id',lambda:decode(bad))
    reject('length_bomb',lambda:decode(MAGIC+HDR.pack(0xffffffff,c)+packed[off:]))
    assert start==(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));return dict(seed=seed,physical_ticks=0,rows=results,denials=denied,gate=all(r['gate'] for r in results[1:]))
def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
    runtime=runtime_package_sha256(Path(__file__).resolve().parents[3]);assert runtime==('87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71',233)
    torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    core=Flat(a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:r=run(core,a.seed);a.out.write_text(json.dumps(dict(scope='P157_wire_point_dictionary',runtime=runtime,assets=ASSETS,seeds={str(a.seed):r}),indent=2,sort_keys=True)+'\n')
    finally:core.close()
if __name__=='__main__':main()
