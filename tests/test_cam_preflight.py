"""Static fake-tensor preflight: native tiny checkpoint and fail-closed boundaries."""
import hashlib
from pathlib import Path
import zipfile
import warnings

import pytest
import torch

from ziwago.organism.trainer_handoff import runtime_source_sha256
from ziwago.research.cam_preflight import preflight_checkpoint
from ziwago.research.__main__ import main


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def native(tmp_path_factory):
    from tools.probes.cam_native_phase21 import _build_forks,SPECS,MODULES,MODE
    from ziwago.app.data import TokenizedDialogPair
    core,*_=_build_forks(17)
    pairs=[TokenizedDialogPair("cam_xxxix_tiny",core.encode_text(q),core.encode_text(a),2.5,split="train") for q,a in SPECS]
    core.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=MODULES,query_preparation_mode=MODE)
    path=tmp_path_factory.mktemp("cam_preflight")/"actual.pt"
    core.save_self_contained_checkpoint(path)
    return path


def test_native_metadata_exact_unique_extent(native):
    payload=torch.load(native,weights_only=True,map_location="cpu")
    unique={};n=0
    def visit(o):
        nonlocal n
        if isinstance(o,torch.Tensor):
            u=o.untyped_storage();unique[u._cdata]=u.nbytes();n+=1
        elif isinstance(o,dict):
            for v in o.values():visit(v)
        elif isinstance(o,(tuple,list,set,frozenset)):
            for v in o:visit(v)
    visit(payload)
    kwargs=dict(expected_sha256=_sha(native),expected_source_sha256=runtime_source_sha256(),expected_tokenizer_sha256=payload["tokenizer_sha256"])
    r=preflight_checkpoint(native,**kwargs)
    assert r["status"]=="STATIC_READY_FOR_EXACT_NATIVE_PREFLIGHT",r
    assert r["metadata"]["unique_fake_storage_count"]==len(unique)
    assert r["metadata"]["unique_fake_storage_bytes"]==sum(unique.values())
    assert r["metadata"]["tensor_metadata_count"]==n>len(unique)
    assert not any(r[k] for k in ("G3_tested","release_permitted","model_constructed","tensor_data_materialized","full_native_validation"))
    assert r["hashed_bytes"]==native.stat().st_size
    assert _sha(native)==kwargs["expected_sha256"]


def test_negative_pins_archive_and_cli(native,tmp_path,monkeypatch):
    kw=dict(expected_sha256=_sha(native),expected_source_sha256=runtime_source_sha256(),expected_tokenizer_sha256="a"*64)
    def check(path=native,**changes):
        return preflight_checkpoint(path,**{**kw,**changes})
    def blocked(r,reason):
        assert r["status"]=="BLOCKED" and not r["release_permitted"]
        assert any(x.startswith(reason) for x in r["blockers"]),r
    blocked(check(expected_sha256="0"*64),"CHECKPOINT_SHA_MISMATCH")
    blocked(check(expected_source_sha256="0"*64),"SOURCE_PIN_MISMATCH")
    blocked(check(expected_tokenizer_sha256="0"*64),"STATIC_METADATA_REJECTED")
    blocked(check(expected_source_sha256=None),"SOURCE_PIN_REQUIRED")
    blocked(check(expected_tokenizer_sha256=None),"TOKENIZER_PIN_REQUIRED")
    blocked(check(tmp_path/"absent.pt"),"CHECKPOINT_NOT_AVAILABLE")
    duplicate=tmp_path/"duplicate.pt";duplicate.write_bytes(native.read_bytes())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with zipfile.ZipFile(duplicate,"a") as z:
            name=next(n for n in z.namelist() if n.endswith("/data.pkl"))
            z.writestr(name,b"duplicate")
    blocked(check(duplicate,expected_sha256=_sha(duplicate)),"STATIC_METADATA_REJECTED")
    payload=torch.load(native,weights_only=True,map_location="cpu")
    payload["not_allowlisted"]=Path("not-a-native-type")
    bad=tmp_path/"unsafe.pt";torch.save(payload,bad)
    blocked(check(bad,expected_sha256=_sha(bad)),"STATIC_METADATA_REJECTED")
    import ziwago.research.cam_preflight as module
    original=module._host_limits
    def scarce(*args):
        d=original(*args);d["planned_ram_cap_bytes"]=1;return d
    monkeypatch.setattr(module,"_host_limits",scarce)
    blocked(check(),"STATIC_RAM_SCREEN_EXCEEDS_CAP")
    out=tmp_path/"report.json"
    args=["preflight","--checkpoint",str(native),"--expected-sha256",kw["expected_sha256"],"--expected-tokenizer-sha256","a"*64,
          "--expected-source-sha256",kw["expected_source_sha256"],"--out",str(out)]
    main(args)
    assert out.exists()
    with pytest.raises(SystemExit):main(args)
