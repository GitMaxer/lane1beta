"""Independent source-reconstructed proof and actual separate process smoke."""
from pathlib import Path
import pytest
from ..hkb.body import KnowledgeBody
from ..hkb.contract import encode,decode
from .process_contextual_cold_observer import make_bootstrap,reconstruct,run_case
from .benchmark_process_contextual_cold_observer import _verify_current,_transport_sim

def test_explicit_cold_recipe_independent_local_proofs_and_bad_expectation():
    raw,recipe=make_bootstrap(seed=63033,engine='single',split=False)
    a=KnowledgeBody.loads(raw);b=KnowledgeBody.loads(raw)
    assert a._owner is not b._owner and a.dumps()==b.dumps()==raw
    args=reconstruct(a,decode(recipe,16<<20));other=reconstruct(b,decode(recipe,16<<20))
    assert args==other
    d=decode(recipe,16<<20);d['fit'][0]['left']['identity']='wrong-identity'
    with pytest.raises(ValueError):reconstruct(b,d)
    assert a.dumps()==b.dumps()==raw

def test_actual_process_boundary_full_structured_and_source_refusal(tmp_path):
    raw,recipe=make_bootstrap(seed=63021,engine='multi',split=True)
    full=run_case(tmp_path/'full',raw,recipe,'full')
    compact=run_case(tmp_path/'structured',raw,recipe,'structured_reissue',('current','stale','revoked','foreign'))
    expanded=run_case(tmp_path/'expanded',raw,recipe,'structured_expand_compare')
    expected=_verify_current(full,None)
    assert _verify_current(compact,expected)==expected and _verify_current(expanded,expected)==expected
    assert full['producer']['full_wire_sha']==compact['producer']['full_wire_sha']==expanded['producer']['full_wire_sha']
    assert compact['producer']['wire_sha']==expanded['producer']['wire_sha']
    assert compact['paid_request_bytes']<full['paid_request_bytes'] and compact['one_off_cold_bootstrap_bytes']==len(raw)+len(recipe)
    pids={z['producer']['pid']for z in (full,compact,expanded)}|{r['pid']for z in (full,compact,expanded)for r in z['receivers']}
    assert len(pids)==9
    for r in compact['receivers'][1:]:
        assert r['actual_source_restore_mode']=='cold_changed_archive'and r['additional_negative_archive_bytes']>0
    for z in (full,compact,expanded):
        assert z['producer']['process_peak_rss_bytes']>0 and all(r['process_peak_rss_bytes']>0 for r in z['receivers'])
    for a,b in zip(_transport_sim(full),_transport_sim(compact),strict=True):assert b['request_ms']<a['request_ms']

def test_paid_local_transport_files_are_not_model_or_native_lease(tmp_path):
    raw,recipe=make_bootstrap(seed=63035,engine='single',split=False)
    d=decode(recipe,16<<20)
    assert set(d)=={'version','namespace','engine','max_reads','specs','fit','select','contexts'}
    assert not any(k in d for k in ('proof','lease','native_c','zap','source_authority'))

def test_paid_process_envelope_mismatch_before_local_source_setup(tmp_path,monkeypatch):
    from . import process_contextual_cold_observer as proc
    wire=b'{}';(tmp_path/'wire.bin').write_bytes(wire)
    meta=dict(version='goa.n63.paid-contextual-request.v1',path='full',engine='multi',max_reads=4096,
        wire_bytes=len(wire),wire_sha='0'*64,recipe_sha='1'*64,baseline_archive_sha='2'*64,commitment='3'*64)
    (tmp_path/'request.json').write_bytes(encode(meta))
    def forbidden(*a,**kw):raise AssertionError('malformed transport attempted local source setup')
    monkeypatch.setattr(proc,'_setup',forbidden)
    with pytest.raises(ValueError,match='explicit paid request transport mismatch'):proc.receiver(tmp_path,'full')
    from hashlib import sha256
    meta['wire_sha']=sha256(wire).hexdigest();(tmp_path/'request.json').write_bytes(encode(meta))
    with pytest.raises(ValueError,match='explicit paid request transport mismatch'):proc.receiver(tmp_path,'structured_reissue')
