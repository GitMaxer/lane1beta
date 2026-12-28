"""Actual native DHT SBC exact checkpoint transport, plus larger DHT-only case."""
import argparse,copy,io,json,tempfile,zlib,hashlib
from pathlib import Path
import torch
from tools.probes.cam_native_phase9 import _build_forks,curriculum,_wave,_same_exposure,POLICIES,inventory
from tools.probes.cam_native_phase29 import exercise
from ziwago.research.cam_checkpoint_dht_codes import pack_dht_checkpoint_payload,unpack_dht_checkpoint_payload,_owner
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from ziwago.research.cam_stepwise import _identity

def encoded(x):
    b=io.BytesIO();torch.save(x,b);return b.getvalue()
def stats(dense,packed,env):
    return dict(raw_bytes=len(dense),packed_bytes=len(packed),raw_zlib=len(zlib.compress(dense,6)),packed_zlib=len(zlib.compress(packed,6)),
        references=env["references"],unique_codes=env["code_count"],code_storage_bytes=env["code_storage"].numel(),n_blocks=env["n_blocks"],block_len=env["block_len"],
        raw_archive_sha256=hashlib.sha256(dense).hexdigest(),packed_archive_sha256=hashlib.sha256(packed).hexdigest(),logical_sha256=env["logical_sha256"])

def run(seed,load):
    c,old,*_=_build_forks(seed);wave,*_=inventory();source=runtime_source_sha256();origin=c.export_runtime_state();init=data_sha256(origin)
    def restore(state,digest):
        c.load_runtime_state(state,remove_missing_attributes=True);assert _identity(c)==digest
    def normalized():
        state=c.export_runtime_state();state["core"].pop("loaded_checkpoint_path",None);return data_sha256(state)
    try:
        make,indices=curriculum(c,old,1,"cam_dht_codes_old");p,plan=_wave(c,make,indices,1,init,source,policy=POLICIES["native"],contrast=0.,pilot=True)
        restore(origin,init);oldt,_=_wave(c,make,indices,1,init,source,policy=POLICIES["native"],contrast=.5,plan=plan);_same_exposure(p,oldt)
        newt=None
        if load==32:
            state=c.export_runtime_state();anchor=data_sha256(state);make,indices=curriculum(c,wave,1,"cam_dht_codes_new")
            p,plan=_wave(c,make,indices,2,anchor,source,policy=POLICIES["native"],contrast=0.,pilot=True)
            restore(state,anchor);newt,_=_wave(c,make,indices,2,anchor,source,policy=POLICIES["native"],contrast=.5,plan=plan);_same_exposure(p,newt)
        state=c.export_runtime_state();anchor=data_sha256(state);logical=normalized();h=c.life.hippo.episodic
        assert len(h.episodes)==load
        dht_sha=data_sha256([h.vsa_dht.episodes_vsa,h.vsa_dht.episode_slot_codes,h.vsa_dht.shard_buckets]);native={}
        with tempfile.TemporaryDirectory(prefix="cam_native_dht_codes_") as folder:
            root=Path(folder);original=root/"original.pt";rebuilt=root/"rebuilt.pt"
            c.save_self_contained_checkpoint(original);restore(state,anchor)
            payload=torch.load(original,map_location="cpu",weights_only=False);dg=data_sha256(payload);dense=encoded(payload)
            envelope=pack_dht_checkpoint_payload(payload);packed=encoded(envelope)
            decoded=unpack_dht_checkpoint_payload(torch.load(io.BytesIO(packed),map_location="cpu",weights_only=True))
            assert data_sha256(decoded)==dg
            rebuilt.write_bytes(encoded(decoded))
            for mode,path in (("canonical",original),("restored",rebuilt)):
                restore(state,anchor);validation=c.load_self_contained_checkpoint(path)
                assert normalized()==logical
                h=c.life.hippo.episodic;assert data_sha256([h.vsa_dht.episodes_vsa,h.vsa_dht.episode_slot_codes,h.vsa_dht.shard_buckets])==dht_sha
                native[mode]=dict(validation=validation,exercise=exercise(c),normalized_after=normalized())
            assert native["canonical"]==native["restored"]
        read=stats(dense,packed,envelope)
        print(seed,load,read,flush=True)
        return dict(seed=seed,load=load,source_sha256=source,canonical_logical_sha=dg,dht_sha256=dht_sha,normalized_start=logical,
                    training_ticks=oldt["physical_ticks"]+(0 if newt is None else newt["physical_ticks"]),native=native,storage=read,initial_restored=True)
    finally:restore(origin,init)

def standalone(seed,load):
    from ziwago.memory.hippocampus import SBCVSAShardedHippocampus
    from ziwago.cortex.moe_cortex import export_runtime_tree,load_runtime_tree
    h=SBCVSAShardedHippocampus(n_blocks=16,block_len=64,seed=seed);g=torch.Generator().manual_seed(seed+load)
    for i in range(load):
        codes=[tuple(torch.randint(0,64,(16,),generator=g).tolist()) for _ in range(4)]
        h.store_composite_episode(codes,salience=.5+(i%5)*.1,ca1_mismatch=.2)
    assert len(h.episodes_vsa)==load
    tree=export_runtime_tree(h)
    p={"schema_version":"fixture_only","core_runtime_state":{"core":{"life":{"attributes":{"hippo":{"attributes":{"episodic":{"attributes":{"episodes":[],"vsa_dht":tree}}}}}}}}}
    dense=encoded(p);digest=data_sha256(p);env=pack_dht_checkpoint_payload(p);packed=encoded(env)
    decoded=unpack_dht_checkpoint_payload(torch.load(io.BytesIO(packed),map_location="cpu",weights_only=True))
    assert data_sha256(decoded)==digest
    other=SBCVSAShardedHippocampus(n_blocks=16,block_len=64,seed=seed)
    t=decoded["core_runtime_state"]["core"]["life"]["attributes"]["hippo"]["attributes"]["episodic"]["attributes"]["vsa_dht"]
    other=load_runtime_tree(other,t,_remove_missing_attributes=True)
    assert data_sha256(export_runtime_tree(other))==data_sha256(export_runtime_tree(h))
    n=0
    for eid in list(sorted(h.episodes_vsa))[::max(1,load//32)]:
        code=h.episode_slot_codes[eid]
        assert h.retrieve_multiprobe(code,ca1_mismatch=.25,top_k=3)==other.retrieve_multiprobe(code,ca1_mismatch=.25,top_k=3)
        assert h.ppr_associative_recall(query_slot_codes=code,top_k=3)==other.ppr_associative_recall(query_slot_codes=code,top_k=3)
        n+=1
    return dict(seed=seed,load=load,storage=stats(dense,packed,env),matched_queries=n,actual_native_stores=load,exact=True)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seeds",type=int,nargs="+",default=[619,631,641]);p.add_argument("--loads",type=int,nargs="+",choices=[8,32],default=[8,32]);p.add_argument("--standalone",action="store_true");p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    if a.out.exists() or not 1<=len(a.seeds)<=5 or len(a.seeds)!=len(set(a.seeds)):p.error("Unique bounded native seeds and output")
    rows=[run(s,l) for s in a.seeds for l in a.loads]
    scale=[standalone(a.seeds[0],l) for l in (64,256,1024)] if a.standalone else []
    with a.out.open("x") as f:json.dump(dict(status="ACTUAL_NATIVE_DHT_CODE_CHECKPOINT",fixtures=rows,standalone=scale,G3_tested=False,release_permitted=False),f,separators=(",",":"),allow_nan=False)
if __name__=="__main__":main()
