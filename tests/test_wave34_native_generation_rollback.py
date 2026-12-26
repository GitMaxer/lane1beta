"""Late native generation failure restores complete runtime SHA exactly."""
from unittest.mock import patch

import pytest

from test_v19_spiking_language import tiny_core
from ziwago.organism.trainer_handoff import data_sha256


MASKS = ("last_zonal_source_mask_any", "last_zonal_source_mask_count",
         "last_final_mesh_zonal_source_mask_any")


def _counts(core):
    out=[]
    for col in core.moe_cortex.columns:
        for name in ("w_ff","w_fb","w_rec"):
            syn=getattr(col,name)
            out.append((int(syn.last_useful_nnz),int(syn.cumulative_useful_nnz)))
    return out


def test_native_late_failure_restores_missing_and_existing_telemetry_then_commits():
    c=tiny_core()
    # This fixture intentionally bypasses the production constructor.
    c._neuromod_reference=dict(c._raw_neuromod_gains())
    r=c.dendritic_plateau_readout
    for i in range(1,17):r._ensure_token_col(i)
    loop=c.spiking_language_loop
    loop.ensure_tokens(r.col_to_tok)
    assert not any(hasattr(loop,k) for k in MASKS)
    orig=c._language_token_distribution
    prompt="neurons integrate sensory signals"

    def failure():
        before=data_sha256(c.export_runtime_state())
        masks_before={k:getattr(loop,k) for k in MASKS if hasattr(loop,k)}
        counters_before=_counts(c)
        observed=[]
        def injected(*args,**kwargs):
            orig(*args,**kwargs)
            observed.append((_counts(c),{k:getattr(loop,k) for k in MASKS}))
            raise RuntimeError("injected late native decoder failure")
        with patch.object(c,"_language_token_distribution",side_effect=injected):
            with pytest.raises(RuntimeError,match="injected late native decoder failure"):
                c.pure_neural_generate_response(prompt,max_tokens=4)
        assert len(observed)==1, "the native decoder must actually execute before failure"
        assert observed[0][0]!=counters_before
        assert set(observed[0][1])==set(MASKS)
        assert {k:getattr(loop,k) for k in MASKS if hasattr(loop,k)}==masks_before
        assert _counts(c)==counters_before
        assert data_sha256(c.export_runtime_state())==before

    # Repeated failure on the same instance, no checkpoint reload.
    failure()
    failure()
    before=data_sha256(c.export_runtime_state())
    counters_before=_counts(c)
    result=c.pure_neural_generate_response(prompt,max_tokens=4)
    assert isinstance(result,dict)
    assert data_sha256(c.export_runtime_state())!=before
    assert _counts(c)!=counters_before
    assert all(hasattr(loop,k) for k in MASKS)

    # Existing fields in the before-image must be restored, not deleted.
    # An unmistakable isolated telemetry value ensures actual overwrite.
    loop.last_zonal_source_mask_count+=12345
    failure()
    failure()
