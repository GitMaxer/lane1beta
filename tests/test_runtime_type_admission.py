"""Data-only runtime markers: valid type identity, malformed preflight atomicity."""
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from test_organism_load import state_fingerprint
from test_v19_spiking_language import tiny_core
from ziwago.config import USNeuronCfg
from ziwago.cortex.moe_cortex import (
    export_runtime_tree, load_runtime_tree, validate_runtime_tree_data,
)


@pytest.mark.parametrize('name', ['torch.manual_seed', 'torch.Tensor', 'torch.nn',
                                  'torch.pi', 'torch.device'])
def test_torch_marker_rejects_non_dtype_attributes(name):
    state = {'__torch_type__': name}
    with pytest.raises(ValueError, match='Invalid runtime torch type'):
        validate_runtime_tree_data(state)
    # Reject the marker even when a caller invokes the low-level loader directly.
    with pytest.raises(ValueError, match='must resolve to a dtype'):
        load_runtime_tree(None, state)


@pytest.mark.parametrize('tag', ['torch.nn.functional:relu', 'torch.nn.functional:torch',
                                 'types:resolve_bases', 'ziwago.config:field'])
def test_object_marker_rejects_non_classes_in_allowed_modules(tag):
    state = {'__object__': tag, 'attributes': {}}
    with pytest.raises(ValueError, match='Invalid runtime object tag'):
        validate_runtime_tree_data(state)
    with pytest.raises(ValueError, match='must resolve to a class'):
        load_runtime_tree(None, state)


@pytest.mark.parametrize('value', [torch.float32, torch.float64, torch.bool, torch.int32,
                                  torch.bfloat16, torch.complex64, torch.device('cpu'),
                                  torch.device('cuda:1'), torch.device('meta')])
def test_exported_dtype_device_markers_roundtrip(value):
    state = export_runtime_tree(value)
    validate_runtime_tree_data(state)
    restored = load_runtime_tree(None, state)
    assert type(restored) is type(value)
    assert restored == value


def test_valid_object_tags_and_legacy_class_alias_roundtrip():
    state = export_runtime_tree(USNeuronCfg())
    legacy = deepcopy(state)
    legacy['__object__'] = legacy['__object__'].replace('ziwago.', 'neuroweave10.', 1)
    for payload in (state, legacy, export_runtime_tree(SimpleNamespace(value=7))):
        validate_runtime_tree_data(payload)
        restored = load_runtime_tree(None, payload)
        assert export_runtime_tree(restored)['attributes'] == payload['attributes']


@pytest.mark.parametrize('section', ['core', 'moe_cortex', 'bpe_cache'])
@pytest.mark.parametrize('marker,match', [
    ({'__object__': 'torch.nn.functional:relu', 'attributes': {}}, 'Invalid runtime object tag'),
    ({'__torch_type__': 'torch.Tensor'}, 'Invalid runtime torch type'),
])
def test_actual_runtime_restore_rejects_before_owner_writes(section, marker, match):
    core = tiny_core()
    snapshot = core.export_runtime_state()
    before = state_fingerprint(snapshot)
    owner = core.moe_cortex.columns[0].w_ff.w_slow
    version = owner._version
    malformed = deepcopy(snapshot)
    malformed['core']['seed'] = 991
    malformed['moe_cortex']['state']['attributes']['_codec_probe'] = torch.ones(3)
    target = (malformed['moe_cortex']['state']['attributes'] if section == 'moe_cortex'
              else malformed[section])
    if section == 'bpe_cache' and target is None:
        malformed[section] = target = {}
    target['_codec_bad_type'] = marker
    # A rejected payload must not enter apply/rollback or mutate even earlier keys.
    with patch.object(type(core), '_apply_runtime_state_snapshot', autospec=True) as apply:
        with pytest.raises(ValueError, match=match):
            core.load_runtime_state(malformed)
        apply.assert_not_called()
    assert core.moe_cortex.columns[0].w_ff.w_slow is owner
    assert owner._version == version
    assert state_fingerprint(core.export_runtime_state()) == before
