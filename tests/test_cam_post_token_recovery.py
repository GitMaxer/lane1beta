"""Actual native post-token budget and pure policy bounds; no target oracle."""
import pytest
from contextvars import copy_context
from ziwago.research.cam_post_token_recovery import PostTokenRecoveryPolicy,next_cap,post_token_recovery_trial
from ziwago.research.cam_native_retry_controller import NativeRetryPolicy,_raw_generation
from ziwago.research.cam_stepwise import _identity

def test_post_token_budget_is_prefix_and_total_bounded():
    p=PostTokenRecoveryPolicy(4,5)
    assert next_cap(p,1,[],0)==1
    assert next_cap(p,1,[7],1)==4
    assert next_cap(p,1,[7,8],4)==1
    assert next_cap(p,1,[7,8],5)==0
    with pytest.raises(ValueError):PostTokenRecoveryPolicy(3,5)
    with pytest.raises(ValueError):PostTokenRecoveryPolicy(4,6)
    with pytest.raises(ValueError):next_cap(p,1,[7],6)
    with pytest.raises(ValueError):NativeRetryPolicy(recovery_windows=0,post_token_recovery=p)
    with pytest.raises(ValueError):NativeRetryPolicy(recovery_windows=2)
    assert NativeRetryPolicy(recovery_windows=1,post_token_recovery=p).post_token_recovery==p

def test_actual_native_read_only_scope_raw_and_revoked():
    from tools.probes.cam_native_phase66 import build_scaled
    c,_=build_scaled(1463);before=_identity(c)
    a=_raw_generation(c,"cuefam4 corge",1,post_token_recovery=PostTokenRecoveryPolicy(1,5))
    b=_raw_generation(c,"cuefam4 corge",1,post_token_recovery=PostTokenRecoveryPolicy(4,5))
    assert a["native_surface_verified"] and b["native_surface_verified"] and _identity(c)==before
    assert a["raw_decisions"][0]==b["raw_decisions"][0]
    assert sum(x["extra_windows"] for x in b["post_token_budget"])<=5
    with c.evaluation_context(strict_content=True):
        with post_token_recovery_trial(c,PostTokenRecoveryPolicy(2,5),disposable=True):
            stale=copy_context()
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(1) as pool:
                with pytest.raises(RuntimeError,match="Expired or foreign|another or expired"):pool.submit(stale.run,c.step).result(timeout=10)
    with pytest.raises(RuntimeError,match="Expired or foreign"):stale.run(c.step)
    assert _identity(c)==before


@pytest.mark.parametrize("cohort,seeds",[
    ("reference",[1283,1463,1471]),("fresh",[1501,1511,1517]),("extension",[1523,1531]),
])
def test_archived_fixed_w_actual_post_token_audit(cohort,seeds):
    import gzip,hashlib,json
    from pathlib import Path
    from tools.probes.cam_post_token_recovery_audit import audit
    root=Path(__file__).resolve().parents[1]/"docs"/"archive"
    prefix=f"cam_phase116_post_token_{cohort}"
    buf=gzip.decompress((root/f"{prefix}_2026-12-28.json.gz").read_bytes())
    saved=json.loads((root/f"{prefix}_audit_2026-12-28.json").read_text())
    assert hashlib.sha256(buf).hexdigest()==saved["raw_sha256"]
    rows=audit(json.loads(buf))
    assert [r["seed"] for r in rows]==seeds
    for actual,expected in zip(rows,saved["rows"],strict=True):
        for k in ("seed","fixture_variant","projector_sha256","prior_reference","comparisons"):
            assert actual[k]==expected[k]
        for k in ("chosen","eligible_silent","actual_capture"):
            assert actual["train"][k]==expected["train"][k]
        for a,b in zip(actual["train"]["attempts"],expected["train"]["attempts"],strict=True):
            for k in ("cap","adopted","admission"):assert a[k]==b[k]
            if a["certificate"] is None:assert b["certificate"] is None
            else:
                for k in ("status","writes"):assert a["certificate"][k]==b["certificate"][k]
        for cap,a in actual["arms"].items():
            b=expected["arms"][cap]
            for k in ("extra_windows","extra_ticks"):assert a[k]==b[k]
            assert a["native"]["arms"]==b["native"]["arms"]
            for k in ("status","writes"):assert a["native"]["certificate"][k]==b["native"]["certificate"][k]
        learned=[actual["arms"][f"cap{n}"]["native"]["arms"]["learned_phase_aligned"] for n in (1,2,4)]
        assert learned[1]==learned[2]
        cmp=actual["comparisons"]["1_to_2"]["learned_phase_aligned"]
        if actual["seed"]==1463:
            assert [x["known_supported_exact"] for x in learned]==[3,5,5]
            assert [x["invalid_halt"] for x in learned]==[3,6,6]
            assert len(cmp["silence"])==6 and {x["after"] for x in cmp["silence"]}=={"fresh_eos"}
            assert cmp["new_retry"]==1 and cmp["removed_retry"]==0
        else:
            assert learned[0]==learned[1] and cmp["silence"]==[]
