"""Actual native compiled block similarity vs plain and same-guard controls."""
import argparse,json,time,statistics
from pathlib import Path
from contextlib import nullcontext
from tools.probes.cam_native_phase48 import make,_build_forks,MODULES,MODE
from ziwago.research.cam_context import FactKey
from ziwago.research.cam_train_transport import training_transport_trial
from ziwago.research.cam_context_transport import ContextTransport
from ziwago.research.cam_episode_chronology import episode_chronology_trial
from ziwago.research.cam_compiled_block_similarity import compile_blocks,compiled_block_trial
from ziwago.research.cam_yoked_training import training_manifest
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from ziwago.research.cam_stepwise import _identity

MODES=("plain","observe","compiled","compiled_identity")
def run(seed,load):
    c,*_=_build_forks(seed);keys=tuple(FactKey(f"entity-{k}","response",f"scenario-{k}") for k in range(load//8));pairs,dec,line=make(c,keys)
    source=runtime_source_sha256();origin=c.export_runtime_state();init=data_sha256(origin);manifest=training_manifest(pairs,MODULES,1,MODE)
    try:
        with training_transport_trial(c,policy=ContextTransport(),query_mode=MODE,train_pairs=pairs,training_sha256=manifest,anchor_sha256=init,source_sha256=source,disposable=True),episode_chronology_trial(
            c,train_pairs=pairs,declarations=line,training_sha256=manifest,anchor_sha256=init,source_sha256=source,disposable=True) as chrono:
            c.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=MODULES,query_preparation_mode=MODE)
        anchor=_identity(c);h=c.life.hippo.episodic;dht=h.vsa_dht;allids=sorted(dht.episodes_vsa);assert len(allids)==load
        t=time.perf_counter();index=compile_blocks(dht,disposable=True);build=time.perf_counter()-t
        query_ids=allids[:min(16,load)]
        queries=[(eid,mismatch) for eid in query_ids for mismatch in (.1,.55)]
        outputs={};timing={m:[] for m in MODES};orders=[]
        for rep in range(4):
            shift=(rep+seed)%4;order=MODES[shift:]+MODES[:shift];orders.append(order)
            for mode in order:
                scope=nullcontext(None) if mode=="plain" else compiled_block_trial(index,mode=mode,disposable=True)
                t=time.perf_counter()
                with scope as receipt:
                    setup=time.perf_counter()-t;before=time.perf_counter();rows=[]
                    for eid,mismatch in queries:
                        cue=dht.episode_slot_codes[eid]
                        direct=dht.retrieve_multiprobe(cue,ca1_mismatch=mismatch,top_k=3)
                        ppr=dht.ppr_associative_recall(query_slot_codes=cue,top_k=5,_query_retrieval=direct)
                        rows.append(dict(eid=eid,mismatch=mismatch,direct=direct,ppr=ppr))
                    elapsed=time.perf_counter()-before
                timing[mode].append(dict(setup_seconds=setup,query_seconds=elapsed,receipt=receipt))
                if mode not in outputs:outputs[mode]=rows
                else:assert outputs[mode]==rows
        assert all(outputs[m]==outputs["plain"] for m in MODES)
        assert _identity(c)==anchor
        dual=c.life.hippo;life={}
        cue=h.episodes[0][5]["query"].clone()
        for mode in MODES:
            scope=nullcontext(None) if mode=="plain" else compiled_block_trial(index,mode=mode,disposable=True)
            with c.evaluation_context(strict_content=True),scope as receipts:
                rows=[]
                for _ in range(12):
                    b=int(c.chemistry.tick);out=c.life.tick(c,cue.clone(),token_event=True);hip=c.life._last_hippo
                    assert hip is not None and int(c.chemistry.tick)==b+1
                    votes,status,diag=dual.language_evidence(hip,cue,[],return_diagnostics=True)
                    rows.append(dict(tick=b+1,source_ids=hip.recalled_episode_ids,votes=votes,status=status,diagnostics=diag,
                         native_spikes_sha=data_sha256(out.combined_spikes)))
            assert _identity(c)==anchor
            life[mode]=dict(rows=rows,receipt=receipts)
        assert all(life[m]["rows"]==life["plain"]["rows"] for m in MODES)
        stale=compile_blocks(dht,disposable=True);dht._evict_episode(allids[0])
        try:
            with compiled_block_trial(stale,mode="compiled_identity",disposable=True):pass
        except ValueError:rejected=True
        else:raise RuntimeError("Stale native block snapshot admitted")
        print(seed,load,len(index.packed),len(index.identities),{m:statistics.median(v["query_seconds"] for v in timing[m]) for m in MODES},flush=True)
        return dict(seed=seed,load=load,source_sha256=source,training_ticks=int(c.chemistry.tick),stored=len(chrono),unique_codes=len(index.packed),native_identity_count=len(index.identities),
            build_seconds=build,queries=queries,outputs=outputs,timing=timing,orders=orders,life=life,stale_rejected=rejected,initial_restored=True)
    finally:c.load_runtime_state(origin,remove_missing_attributes=True);assert _identity(c)==init
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seeds",type=int,nargs="+",default=[643,647,653]);p.add_argument("--loads",type=int,nargs="+",default=[8,32,64]);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    if a.out.exists() or not 1<=len(a.seeds)<=5 or len(a.seeds)!=len(set(a.seeds)) or any(x not in (8,32,64) for x in a.loads):p.error("Bounded conditions")
    rows=[run(s,n) for s in a.seeds for n in a.loads]
    with a.out.open("x") as f:json.dump(dict(status="ACTUAL_NATIVE_COMPILED_BLOCK_SIMILARITY",fixtures=rows,G3_tested=False,release_permitted=False),f,separators=(",",":"),allow_nan=False)
if __name__=="__main__":main()
