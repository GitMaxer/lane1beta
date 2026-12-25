import pytest
import torch

from tools.slot_readout_candidate import (CAPTURE_FORMAT, CANDIDATE_FORMAT,
    BUNDLE_FORMAT, decoder_from_bundle, fit_candidate, sha_file, sha_tensor, validate_capture)
from ziwago.cognition.language.coincidence_sll import CoincidenceLanguageLoop
from ziwago.cognition.language.role_vsa import operator_sha256


def fixture_bundle(tmp_path):
    topology = {'columns': 2, 'neurons_per_column': 128}
    ids = [11, 42]
    paths = [('token_ids',), ('token_to_col',), ('w_projector',), ('mesh_vector_encoder',), ('temporal_encoder',)]
    g = torch.Generator().manual_seed(8)
    vals = [ids, {11: 0, 42: 1}, torch.nn.functional.normalize(torch.randn(516, 2, generator=g), dim=0),
            torch.randn(128, 256, generator=g), torch.randn(256, 128, generator=g)]
    b = {'format': BUNDLE_FORMAT, 'role_operator_sha256': operator_sha256(), 'topology': topology,
         'slots': {'decoder_sll': {'manifest': {'slot_id': 'decoder_sll', 'role_vsa_sha': operator_sha256(),
                                    'binding_slice': [128, 384], 'topology': topology,
                                    'sll': {'d_features': 516, 'sll_architecture_id': CoincidenceLanguageLoop.ARCHITECTURE}},
                                  'payload': {'runtime_version': 1, 'paths': paths, 'values': vals}}}}
    bp = tmp_path / 'fixture_bundle.pt'
    torch.save(b, bp)
    _, identity = decoder_from_bundle(b)
    return bp, identity, b


def fixture_capture(bp, identity):
    # Synthetic fixture validates plumbing only. It never counts as genuine live evidence.
    rows = [('train16', 'shift_on', f'train{i}') for i in range(16)] + [
        ('heldout8', branch, f'held{i}') for branch in ('shift_on', 'shift_off', 'role_reversed') for i in range(8)]
    x = torch.zeros(len(rows), 516)
    labels = []
    examples = []
    for i, (split, branch, pair) in enumerate(rows):
        target = 11 if i % 2 == 0 else 42
        x[i, i % 2 + 5] = 1.
        labels.append(target)
        examples.append({'split': split, 'branch': branch, 'pair': pair, 'target_id': target,
                         'event': True, 'zonal_spikes': 1, 'feature_sha256': sha_tensor(x[i])})
    return {'format': CAPTURE_FORMAT, 'source_bundle_sha256': sha_file(bp), 'decoder_identity': identity,
            'seed': 123, 'frozen_fingerprint_before': '1'*64, 'frozen_fingerprint_after': '1'*64,
            'features': x, 'target_ids': torch.tensor(labels), 'event_mask': torch.ones(len(rows), dtype=torch.bool),
            'examples': examples}


def test_bound_capture_rejects_mismatched_hash_and_v1_cache(tmp_path):
    bp, identity, _ = fixture_bundle(tmp_path)
    cache = fixture_capture(bp, identity)
    cache['source_bundle_sha256'] = '0'*64
    with pytest.raises(ValueError, match='not pinned'):
        validate_capture(cache, bp, identity)
    cache = fixture_capture(bp, identity)
    cache['format'] = 'ziwago.slot-trainer-capture.v1'
    with pytest.raises(ValueError, match='not pinned'):
        validate_capture(cache, bp, identity)
    cache = fixture_capture(bp, identity)
    cache['features'][0, 3] = 3.
    with pytest.raises(ValueError, match='row identity'):
        validate_capture(cache, bp, identity)


def test_candidate_only_artifact_and_fixed_norms(tmp_path):
    bp, identity, _ = fixture_bundle(tmp_path)
    cache = fixture_capture(bp, identity)
    cp = tmp_path / 'fixture_capture.pt'
    torch.save(cache, cp)
    original = sha_file(bp)
    result = fit_candidate(bp, cp, device=torch.device('cpu'), epochs=3, batch_size=8, lr=.2, anchor=0.)
    assert sha_file(bp) == original
    assert result['format'] == CANDIDATE_FORMAT and 'slots' not in result
    assert result['live_refinement_mode'] == 'chemistry_gain_only'
    assert result['report']['status'] == 'CANDIDATE_ONLY_LIVE_GATE_NOT_RUN'
    assert result['report']['positions'] == 16
    assert result['report']['after']['heldout8/shift_on']['positions'] == 8
    torch.testing.assert_close(result['candidate_projector'].norm(dim=0), torch.ones(2))
    assert result['candidate_projector_sha256'] == sha_tensor(result['candidate_projector'])


def test_method_comparison_preselects_export_and_pins_receiver_seed(tmp_path):
    bp, identity, _ = fixture_bundle(tmp_path)
    cp=tmp_path/'fixed_capture.pt'; torch.save(fixture_capture(bp,identity),cp)
    result=fit_candidate(bp,cp,device=torch.device('cpu'),epochs=3,batch_size=16,lr=.03,anchor=.01,
                         method='ridge',compare_methods=['sgd','adam'],expected_seed=123)
    assert result['receiver_seed']==123 and result['receiver_state_fingerprint']=='1'*64
    assert result['report']['selected_method']=='ridge'
    assert set(result['report']['method_comparison'])=={'sgd','ridge','adam'}
    assert result['report']['selection_uses_heldout'] is False
    assert result['learning_rule_id']=='readout_anchor_centered_ridge_v1'
    with pytest.raises(ValueError,match='seed'):
        fit_candidate(bp,cp,device=torch.device('cpu'),epochs=1,batch_size=16,lr=.1,anchor=0.,expected_seed=124)


def test_prompt_bound_identity_accepts_reversed_pairs_and_rejects_leakage(tmp_path):
    import hashlib
    from tools.slot_readout_candidate import example_id
    bp,identity,_=fixture_bundle(tmp_path); cache=fixture_capture(bp,identity)
    for i,row in enumerate(cache['examples']):
        # Pair name may repeat, including a reverse stimulus under same branch.
        row['pair']='shared_pair'
        row['prompt_sha256']=hashlib.sha256(f'private prompt {i}'.encode()).hexdigest()
        row['example_id']=example_id(row['split'],row['branch'],row['pair'],row['prompt_sha256'])
    x=validate_capture(cache,bp,identity)
    assert len(x['train16/shift_on'][0])==16
    assert len(x['heldout8/role_reversed'][0])==8
    row=cache['examples'][16]; row['prompt_sha256']=cache['examples'][0]['prompt_sha256']
    row['example_id']=example_id(row['split'],row['branch'],row['pair'],row['prompt_sha256'])
    with pytest.raises(ValueError,match='prompt hashes overlap'):validate_capture(cache,bp,identity)
