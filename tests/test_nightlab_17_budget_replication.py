"""R17 proof of exact actual owner budget instruments, no timing thresholds."""
import torch

from tools.probes.nightlab_round17_hash_budget import (
    actual_stage, source_artifacts, hash_pair_bench,
)
from tools.probes.nightlab_round17_restore_replication import clone_counts
from tools.probes.night11_mesh_take_bench import reference, candidate_take
from ziwago.cortex import moe_cortex as mc
from ziwago.organism.trainer_handoff import data_sha256


def test_actual_stage_complete_hash_boundaries_and_small_full_artifact_parity():
    old=torch.get_num_threads();torch.set_num_threads(1)
    try:
        meta,e,b=actual_stage()
        assert meta["pins_per_trial"]==23
        assert meta["probe_calls"]==12 and meta["warmup_calls"]==2
        assert meta["anchor_sha"]==meta["restored_sha"]
        assert meta["instrumented"]["normalized_sha"]==meta["unwrapped"]["normalized_sha"]
        for layout in ("contiguous","strided"):
            a,c=source_artifacts(e,b,17,layout)
            r=hash_pair_bench(a,c,reps=2,calls=1)
            assert r["digest_parity"] and r["tensor_byte_volume"]>=2*516*17*4
            assert a["format"]==c["format"]=="SYNTHETIC_HASH_COST_ONLY"
    finally:
        torch.set_num_threads(old)


def test_current_and_pinned_old_actual_overlap_source_counts():
    old=torch.get_num_threads();torch.set_num_threads(1)
    try:
        receipt=clone_counts()
        assert receipt["prior"]["clones"]==[1,8]
        assert receipt["current"]["clones"]==[1,1]
        assert receipt["exact_payload_alias_version_parity"]
    finally:
        torch.set_num_threads(old)


def test_current_mesh_winner_helper_matches_replicated_reference_and_take():
    g=torch.Generator().manual_seed(919)
    z,p,k=4,64,4
    x=torch.rand(z,1,p,generator=g)
    source=torch.randint(-2,z,(1,p),generator=g)
    target=torch.randint(0,p,(z,p,k),generator=g)
    w=torch.rand(z,p,k,generator=g)
    # This guards that the operation timed historically is still exactly the
    # current native helper, not just an old hand-written approximation.
    expected=data_sha256(mc._zonal_winner_eligibility(x,source,target,w))
    assert data_sha256(reference(x,source,target,w))==expected
    assert data_sha256(candidate_take(x,source,target,w))==expected
