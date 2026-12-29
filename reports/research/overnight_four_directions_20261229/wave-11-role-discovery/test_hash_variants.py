import torch
from ziwago.cortex.genesis_engine import EmergentOntologicalRoleDiscovery
from hash_fields import sparse_native,native_parity,hash_stats,project,cos
from discovery_variants import Variant
from fixtures import training
def test_native_exact_feature_parity():
    texts=[v for _,p,r in training() for v in (p,r)]
    fields=sparse_native(texts,True)
    assert native_parity(texts,fields)<1e-4

def test_full_lexical_feature_preserves_prefix_contrast():
    native=Variant();full=Variant(full=True,ind=True)
    for o in (native,full):
        o.observe_sentence_stdp('contract targetone review')
        o.observe_sentence_stdp('contrast targettwo review')
    assert torch.equal(native.word_context_sdr['targetone'],native.word_context_sdr['targettwo'])
    assert not torch.equal(full.word_context_sdr['targetone'],full.word_context_sdr['targettwo'])

def test_hash_triples_independence():
    s=hash_stats(10000)
    assert s['native']['unique_unordered_triples']<=2048
    assert s['independent']['unique_unordered_triples']>=9990
    assert s['independent']['colliding_pairs']<s['native']['colliding_pairs']

def test_native_prefix_membership_and_exact_schema_variant():
    n=Variant();e=Variant(exact=True)
    for o in (n,e):
        o.register_training_pair('inspect signed contract before review','contract')
        o.register_training_pair('archive signed contrast before review','ready')
    q='inspect signed contrast before review'
    assert n.discover_emergent_role_bindings(q)=={}
    assert e.discover_emergent_role_bindings(q)['contract'][0]=='contrast'

def test_margin_ambiguous_and_not_sufficient_for_negation():
    e=Variant(full=True,exact=True,ind=True,margin=.05)
    for _,p,r in training():e.register_training_pair(p,r)
    assert e.discover_emergent_role_bindings('measure liquid ether after heating')  # 'oil' is absent from native candidate slots
    tie=Variant(full=True,exact=True,ind=True,margin=.05)
    tie.register_training_pair('measure liquid water after heating','water')
    tie.register_training_pair('measure liquid honey after heating','honey')
    tie.register_training_pair('monitor liquid ether after heating','ready')
    assert not tie.discover_emergent_role_bindings('measure liquid ether after heating')
    # A single confidently supported slot is still not a semantic/negation gate.
    assert e.discover_emergent_role_bindings('not record mixing cobalt under pressure')
