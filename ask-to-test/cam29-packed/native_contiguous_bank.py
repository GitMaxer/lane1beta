"""Independent contiguous actual episode trajectory contrast for pinned CAM XXIX packing."""
from __future__ import annotations
import argparse,copy,gc,json,tempfile,time
from pathlib import Path
import torch

from tools.probes.cam_native_phase21 import SPECS,MODULES,MODE,_build_forks
from ziwago.organism_core import ZiwagoOrganism
from ziwago.app.data import TokenizedDialogPair
from ziwago.research.cam_train_transport import training_transport_trial
from ziwago.research.cam_context_transport import ContextTransport
from ziwago.research.cam_episode_chronology import episode_chronology_trial
from ziwago.research.cam_packed_episode import install_packed_bank,unpack_packed_bank,PackedEpisodeBank
from ziwago.research.cam_yoked_training import training_manifest
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from ziwago.research.cam_stepwise import _identity


def exercise(c):
    dual=c.life.hippo;h=dual.episodic;dht=h.vsa_dht
    # Native read-only physical clock with actual observed query source.
    # No evaluation snapshot while packed (explicitly forbidden to avoid
    # hidden full-bank decompression/memoized transient identities).
    c.learning_enabled=False;c.life.learning_enabled=False
    cues=[h.episodes[k][5]["query"].clone() for k in (0,1)]
    graph=[]
    for eid in sorted(dht.episodes_vsa):
        code=dht.episode_slot_codes[eid]
        direct=dht.retrieve_multiprobe(code,ca1_mismatch=.25,top_k=3)
        ppr=dht.ppr_associative_recall(query_slot_codes=code,top_k=3)
        graph.append(dict(eid=eid,direct=direct,ppr=ppr))
    physical=[]
    for cue in cues:
        for _ in range(24):
            b=int(c.chemistry.tick)
            out=c.life.tick(c,cue.clone(),token_event=True)
            actual=c.life._last_hippo
            if int(c.chemistry.tick)!=b+1 or actual is None:raise RuntimeError("Physical native read tick missing")
            votes,status,diag=dual.language_evidence(actual,cue,[],return_diagnostics=True)
            physical.append(dict(tick=b+1,source_ids=actual.recalled_episode_ids,
                predicted_sha256=data_sha256(actual.predicted_next),status=status,votes=votes,diagnostics=diag,
                cortex_sha256=data_sha256(out.combined_spikes)))
    # Isolated real native SWR (not a physiological bout); actual native
    # apical callback with full valid decoded payload and actual CA3 update.
    tick=int(c.chemistry.tick)
    w=ZiwagoOrganism.__new__(ZiwagoOrganism);w.core_organism=c;w.evaluation_depth=0
    stats={"episodes_seen":0,"episodes_written":0,"apical_replay_updates":0,"apical_replay_rows":0,"apical_replay_skipped":0,
           "locators":[],"locator_status_counts":{}}
    report={}
    pre_sequence=data_sha256(h.w_ca3_seq)
    pre_apical=data_sha256(c.dendritic_plateau_readout.w_swr_dend_out)
    out=h.sleep_cycle(adenosine=1.,ach=.1,rem=False,transition_policy="provenance_only",transition_report=report,
                      language_replay_write=w._swr_language_replay_writer(stats))
    if int(c.chemistry.tick)!=tick:raise RuntimeError("Isolated SWR was mislabeled as physical tick")
    return dict(graph=graph,physical=physical,swr=out,transitions=report,apical_stats=stats,
         pre_sequence_sha256=pre_sequence,pre_apical_sha256=pre_apical,sequence_sha256=data_sha256(h.w_ca3_seq),apical_sha256=data_sha256(c.dendritic_plateau_readout.w_swr_dend_out),
         final_bank_sha256=data_sha256(list(h.episodes)))


def run(seed):
    c,*_=_build_forks(seed)
    pairs=[TokenizedDialogPair("cam_xxix_explicit_synthetic_presentation",c.encode_text(q),c.encode_text(a),2.5,split="train") for q,a in SPECS]
    declarations=tuple(("contiguous-trajectory",i) for i in range(len(pairs)))
    source=runtime_source_sha256();origin=c.export_runtime_state();sha=data_sha256(origin)
    manifest=training_manifest(pairs,MODULES,1,MODE)
    try:
        with training_transport_trial(c,policy=ContextTransport(),query_mode=MODE,train_pairs=pairs,training_sha256=manifest,anchor_sha256=sha,source_sha256=source,disposable=True),episode_chronology_trial(c,train_pairs=pairs,declarations=declarations,training_sha256=manifest,anchor_sha256=sha,source_sha256=source,disposable=True) as chrono:
            c.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=MODULES,query_preparation_mode=MODE)
        post=_identity(c)
        bank=data_sha256(c.life.hippo.episodic.episodes)
        # Disk snapshot stores dense baseline separately, not resident in
        # working Python data during packed experiment.
        with tempfile.TemporaryDirectory(prefix="cam_packed_") as d:
            path=Path(d)/"anchor.pt";torch.save(c.export_runtime_state(),path)
            t=time.perf_counter();baseline=exercise(c);dense_seconds=time.perf_counter()-t
            c.load_runtime_state(torch.load(path,map_location="cpu",weights_only=True),remove_missing_attributes=True)
            if _identity(c)!=post:raise RuntimeError("Dense comparison anchor not restored")
            gc.collect();h=c.life.hippo.episodic
            t=time.perf_counter();storage=install_packed_bank(h,expected_sha256=bank,disposable=True);pack_seconds=time.perf_counter()-t
            try:
                assert type(h.episodes) is PackedEpisodeBank
                # Actual forbidden operations fail before native state writes.
                before=data_sha256([h.w_ca3_seq,h.episode_epochs,h.vsa_dht.episodes_vsa])
                for action in (lambda:h.store_episode(torch.zeros(h.cfg.n_ec),torch.zeros(h.cfg.n_dg),torch.zeros(h.cfg.n_ca3),1.,.1),
                               h.repair_language_episode_dht_links,
                               lambda:h.sleep_cycle(adenosine=1.,ach=.1,rem=True),
                               c.export_runtime_state, lambda:data_sha256(h.episodes)):
                    try:action()
                    except (RuntimeError,ValueError) as err:
                        if not any(x in str(err) for x in ("read-only","before runtime export","before logical fingerprint")):raise
                    else:raise RuntimeError("Packed mutation incorrectly admitted")
                if data_sha256([h.w_ca3_seq,h.episode_epochs,h.vsa_dht.episodes_vsa])!=before:
                    raise RuntimeError("Forbidden packed mutation wrote native state")
                # Materialized row is independent of resident data. Check detached mutation and same-API reads.
                packed_bank=h.episodes
                logical=data_sha256(list(packed_bank))
                first=packed_bank[0];reversed_rows=list(reversed(packed_bank));same_reverse=(data_sha256(reversed_rows)==data_sha256(list(packed_bank)[::-1]))
                same_copy=(data_sha256(packed_bank.copy())==logical)
                same_deepcopy=(data_sha256(list(copy.deepcopy(packed_bank)))==logical)
                first_before=data_sha256(first[0]);first[0].add_(1.)  # only detached row, no resident edit
                detached_row_changed=(data_sha256(first[0])!=first_before)
                detached_does_not_mutate=(data_sha256(list(packed_bank))==logical)
                assert same_copy and same_deepcopy and detached_does_not_mutate and detached_row_changed
                # Python list inheritance caveat, not used by current exercised native path.
                interface=dict(logical_records=len(packed_bank),base_list_len=list.__len__(packed_bank),
                               equals_empty_list=packed_bank==[],reversed_rows=len(reversed_rows),reverse_exact=same_reverse,copy_exact=same_copy,
                               detached_row_changed=detached_row_changed,
                               deepcopy_exact=same_deepcopy,decoded_mutation_detached=detached_does_not_mutate)
                print("INTERFACE",seed,interface,flush=True)
                del first,reversed_rows
                materialized_before_exercise=packed_bank.materialized_rows
                t=time.perf_counter();packed=exercise(c);packed_seconds=time.perf_counter()-t
                materialized=h.episodes.materialized_rows-materialized_before_exercise
                if baseline!=packed:raise RuntimeError("Packed native behavior differs from dense")
            finally:unpack_packed_bank(h,expected_sha256=bank,disposable=True)
            assert type(h.episodes) is list and data_sha256(h.episodes)==bank
        return dict(seed=seed,source_commit="19eae681340374d978b6b628f2047bf8f15a7fca",trajectory_mode="contiguous",source_sha256=source,training_manifest=manifest,chronology=chrono,storage=storage,
                    dense_seconds=dense_seconds,packed_seconds=packed_seconds,pack_seconds=pack_seconds,
                    materialized_rows=materialized,interface=interface,native_dense=baseline,native_packed=packed,exact_match=True)
    finally:
        c.load_runtime_state(origin,remove_missing_attributes=True)
        if _identity(c)!=sha:raise RuntimeError("Original native receiver not restored")

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seeds",type=int,nargs="+",default=[61,67,73]);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.out.exists() or not 1<=len(a.seeds)<=5 or len(a.seeds)!=len(set(a.seeds)):p.error("Unused output and unique bounded seeds")
    rows=[]
    for seed in a.seeds:
        r=run(seed);rows.append(r);print(seed,r["storage"],r["materialized_rows"],r["dense_seconds"],r["packed_seconds"],flush=True)
    with a.out.open("x") as f:json.dump(dict(status="ACTUAL_PACKED_EPISODE_BANK_DIAGNOSTIC_NOT_ACCEPTED",fixtures=rows,G3_tested=False,release_permitted=False),f,indent=2,allow_nan=False)
if __name__=="__main__":main()
