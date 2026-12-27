from types import SimpleNamespace as NS
import torch
from ziwago.organism.slot_binding import capture_binding_dependencies, compare_binding_dependencies, fingerprint_tensor


def build(seed):
    g = torch.Generator().manual_seed(seed)
    def rnd(*shape):
        return torch.randn(*shape, generator=g)
    delays=torch.randint(10,50,(2,2),generator=g)
    delays.fill_diagonal_(0)
    return NS(tokenizer_sha256='a'*64, vsa_encoder=NS(hashed_sdr=NS(micro_weights=rnd(2, 4, 3)),
        base_active_bins=torch.randint(0, 4, (3, 2, 2), generator=g,dtype=torch.uint8), w_proj=rnd(3, 8)),
        moe_cortex=NS(w_router=rnd(2, 3), homeostatic_expert_theta=torch.zeros(2),
        synaptic_mesh=NS(zone_targets=torch.randint(0, 4, (2, 4, 2), generator=g), recurrent_targets=torch.randint(0, 4, (4,2), generator=g)),
        lag_plv_router=NS(axonal_delays_ms=delays,ring_len=64)))



def test_fingerprint_is_exact_dtype_shape_and_content():
    x=torch.tensor([[1., 2.]], dtype=torch.bfloat16)
    assert fingerprint_tensor(x) == fingerprint_tensor(x.clone())
    assert fingerprint_tensor(x) != fingerprint_tensor(x.float())
    assert fingerprint_tensor(x) != fingerprint_tensor(x.flatten())


def test_seed_coordinate_mismatch_and_dynamic_separation():
    a, b = build(17), build(17)
    m = capture_binding_dependencies(a)
    assert compare_binding_dependencies(m, capture_binding_dependencies(b))['coordinate_compatible']
    b.moe_cortex.homeostatic_expert_theta.add_(1)
    diff=compare_binding_dependencies(m, capture_binding_dependencies(b))
    assert diff['coordinate_compatible'] and not diff['same_routing_state']
    diff=compare_binding_dependencies(m, capture_binding_dependencies(build(23)))
    assert not diff['coordinate_compatible'] and diff['coordinate_mismatches']
    assert not diff['whole_organism_parity_proven']


def test_missing_legacy_dependencies_are_not_compatibility():
    a = build(17)
    expected = capture_binding_dependencies(a)
    del a.moe_cortex.synaptic_mesh.zone_targets
    diff = compare_binding_dependencies(expected, capture_binding_dependencies(a))
    assert not diff['coordinate_compatible']
    assert diff['unverified_dependencies'] == ['moe_cortex.synaptic_mesh.zone_targets']
