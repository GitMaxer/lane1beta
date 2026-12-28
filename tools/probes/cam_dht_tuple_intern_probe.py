"""Actual native DHT immutable tuple interning, exact reads and subsequent writes."""
import argparse,copy,json
from pathlib import Path
import torch
from tools.probes.cam_native_phase9 import _build_forks,curriculum,_wave,_same_exposure,POLICIES,inventory
from tools.probes.cam_native_phase29 import exercise
from tools.probes.cam_native_phase58 import normalize_runtime_snapshot
from ziwago.research.cam_dht_tuple_intern import intern_native_dht_codes,measure
from ziwago.research.cam_dht_version import _bank_digest
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from ziwago.research.cam_stepwise import _identity

def run(seed,load):
    c,old,*_=_build_forks(seed);wave,*_=inventory();source=runtime_source_sha256();origin=c.export_runtime_state();init=data_sha256(origin)
    def restore(state,digest):
        c.load_runtime_state(state,remove_missing_attributes=True);assert _identity(c)==digest
    try:
        make,idx=curriculum(c,old,1,"cam_dht_tuple_old")
        p,plan=_wave(c,make,idx,1,init,source,policy=POLICIES["native"],contrast=0.,pilot=True)
        restore(origin,init);oldt,_=_wave(c,make,idx,1,init,source,policy=POLICIES["native"],contrast=.5,plan=plan);_same_exposure(p,oldt)
        learn_ticks=oldt["physical_ticks"]
        if load==32:
            current=c.export_runtime_state();a=data_sha256(current);make,idx=curriculum(c,wave,1,"cam_dht_tuple_second")
            p,plan=_wave(c,make,idx,2,a,source,policy=POLICIES["native"],contrast=0.,pilot=True)
            restore(current,a);new,_=_wave(c,make,idx,2,a,source,policy=POLICIES["native"],contrast=.5,plan=plan);_same_exposure(p,new);learn_ticks+=new["physical_ticks"]
        state=c.export_runtime_state();anchor=data_sha256(state);dht=c.life.hippo.episodic.vsa_dht;assert len(dht.episodes_vsa)==load
        def compact():
            h=c.life.hippo.episodic.vsa_dht
            receipt=intern_native_dht_codes(h,expected_sha256=_bank_digest(h),disposable=True)
            assert _identity(c)==anchor
            return receipt
        baseline=exercise(c);restore(state,anchor);storage=compact();repacked=exercise(c)
        assert baseline==repacked
        restore(state,anchor)
        make,idx=curriculum(c,wave[:1],1,"cam_dht_tuple_subsequent");pilot,plan=_wave(c,make,idx,3,anchor,source,policy=POLICIES["native"],contrast=0.,pilot=True)
        restore(state,anchor)
        a,_=_wave(c,make,idx,3,anchor,source,policy=POLICIES["native"],contrast=.5,plan=plan)
        sa,paths=normalize_runtime_snapshot(c.export_runtime_state());restore(state,anchor);storage2=compact()
        b,_=_wave(c,make,idx,3,anchor,source,policy=POLICIES["native"],contrast=.5,plan=plan)
        sb,bpaths=normalize_runtime_snapshot(c.export_runtime_state())
        assert a==b and sa==sb and paths==bpaths
        return dict(seed=seed,load=load,source_sha256=source,actual_training_ticks=learn_ticks,storage=storage,canonical=baseline,interned=repacked,
                    subsequent=dict(before_compact=storage2,after_measure=measure(c.life.hippo.episodic.vsa_dht),native=a,interned=b,normalized_sha=sa),initial_restored=True)
    finally:restore(origin,init)
def standalone(seed,load):
    from ziwago.memory.hippocampus import SBCVSAShardedHippocampus
    h=SBCVSAShardedHippocampus(n_blocks=16,block_len=64,seed=seed);g=torch.Generator().manual_seed(seed+load)
    for i in range(load):
        codes=[tuple(torch.randint(0,64,(16,),generator=g).tolist()) for _ in range(4)]
        h.store_composite_episode(codes,salience=.5+i%5*.1,ca1_mismatch=.2)
    assert len(h.episodes_vsa)==load;other=copy.deepcopy(h);hsh=_bank_digest(other)
    s=intern_native_dht_codes(other,expected_sha256=hsh,disposable=True)
    assert _bank_digest(h)==_bank_digest(other);n=0
    for eid in list(sorted(h.episodes_vsa))[::max(1,load//32)]:
        code=h.episode_slot_codes[eid]
        assert h.retrieve_multiprobe(code,ca1_mismatch=.25,top_k=3)==other.retrieve_multiprobe(code,ca1_mismatch=.25,top_k=3)
        assert h.ppr_associative_recall(query_slot_codes=code,top_k=3)==other.ppr_associative_recall(query_slot_codes=code,top_k=3);n+=1
    return dict(seed=seed,load=load,storage=s,matched_queries=n,actual_native_stores=load,exact=True)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seeds",type=int,nargs="+",default=[877,881,883]);p.add_argument("--loads",type=int,nargs="+",choices=[8,32],default=[8,32]);p.add_argument("--standalone",action="store_true");p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    if a.out.exists() or not 1<=len(a.seeds)<=5 or len(a.seeds)!=len(set(a.seeds)):p.error("Unique bounded native seeds")
    rows=[run(s,l) for s in a.seeds for l in a.loads]
    scale=[standalone(a.seeds[0],l) for l in (64,256,1024)] if a.standalone else []
    with a.out.open("x") as f:json.dump(dict(status="ACTUAL_NATIVE_DHT_TUPLE_INTERN",fixtures=rows,standalone=scale,G3_tested=False,release_permitted=False),f,separators=(",",":"),allow_nan=False)
if __name__=="__main__":main()
