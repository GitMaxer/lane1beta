"""Read-only adversarial audit of authorized local actual raw; CI has compact summary."""
import json,os
from pathlib import Path
import pytest
from experiments.knowledge_core_unification.yellow.y620.evidence import audit

@pytest.fixture(scope='module')
def actual():
    p=os.environ.get('Y620_ARCHIVE')
    if not p:pytest.skip('authorized local native raw only')
    return json.loads(Path(p).read_bytes()),Path(os.environ.get('Y620_VOCAB','data/gpt2/vocab.json')).read_bytes()

def check_mutation(doc,vocab,obj,k,value):
    old=obj[k];obj[k]=value
    try:
        with pytest.raises((ValueError,AssertionError,KeyError)):audit(doc,vocab)
    finally:obj[k]=old

def test_valid(actual):
    doc,vocab=actual;assert audit(doc,vocab)['all_actual_row_bindings_exact']

def test_forged_target(actual):
    doc,vocab=actual;check_mutation(doc,vocab,doc['robust_evidence'][0],'target',0)

def test_held_scope(actual):
    doc,vocab=actual;check_mutation(doc,vocab,doc['robust_evidence'][0],'case_id','held-0-test0')

def test_false_prefix_earned(actual):
    doc,vocab=actual;x=next(x for x in doc['robust_evidence'] if x['position']==1);check_mutation(doc,vocab,x,'actual_prefix',0)

def test_wrong_score_sha(actual):
    doc,vocab=actual;check_mutation(doc,vocab,doc['robust_evidence'][0],'acquired_score_sha','0'*64)

def test_missing_before_round_evidence(actual):
    doc,vocab=actual;check_mutation(doc,vocab,doc['rounds'][0],'evidence_count',0)

def test_compact_evidence():
    x=json.loads(Path(__file__).with_name('28691_evidence.json').read_text())
    assert x['actual_evidence_rows']==20 and x['held_rows_used']==0
    assert x['scope_counts']==dict(historical_A_FIT=4,current_lexical0=8,current_measured_variable=8)
    assert x['actual_earned_native_eos']==10 and x['actual_corrective_next_eventful_eos']==0
    assert x['all_actual_row_bindings_exact'] and x['before_round'][0]['evidence_sha']==x['evidence_sha']
