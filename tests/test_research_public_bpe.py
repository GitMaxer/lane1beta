from types import SimpleNamespace
import pytest
from tools.probes.deep_research_v_public_bpe import cases,check_assets,COLORS


def test_public_bpe_inventory_splits_no_prompt_or_family_overlap():
    core=SimpleNamespace(eos_token_id=50256,encode_text=lambda t:[{"red":1,"blue":2,"green":3,"black":4}[t]])
    inventory=cases(core,709,2,2)
    all_cases=[c for pair in inventory.values() for group in pair for c in group]
    assert len({c.prompt for c in all_cases})==len(all_cases)==16
    assert len({c.family_id for c in all_cases})==16
    assert all(c.target_ids[-1]==50256 for c in all_cases)


def test_pinned_public_asset_guard_fails_unverified(tmp_path):
    (tmp_path/"vocab.json").write_text("{}")
    with pytest.raises(ValueError,match="unverified"):check_assets(tmp_path)
