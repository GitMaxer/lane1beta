import json
from dataclasses import replace
import numpy as np
import pytest
torch = pytest.importorskip("torch")
from ziwago.core.sdr import CompositionalVSABPEEncoder
from .hmt_prefix_composer import HMTPrefixComposer, generation
from .ordered_frame_archive import OrderedFrameStore
from .source_maintenance_transaction import source_pin
from .qualified_frame_session import QualifiedFrameSession

def setup(tmp_path):
    p = tmp_path / "vocab.json"
    p.write_text(json.dumps({"a": 0, "b": 1, "c": 2, "ab": 3, "abc": 4, "bc": 5}))
    m = tmp_path / "merges.txt"
    m.write_text("#version: 0.2\na b\nab c\nb c\n")
    enc = CompositionalVSABPEEncoder(str(p), str(m), n_base=3)
    table, _ = HMTPrefixComposer(enc).compile(tuple(range(enc.vocab_size)))
    store = OrderedFrameStore(table, source_generation=source_pin(generation(enc)))
    def blobs(rows):
        return [store.encode(r, expected_source=store.source, expected_owner=store.owner) for r in rows]
    return enc, table, blobs

def test_two_sessions_same_source_owner_are_not_interchangeable(tmp_path):
    enc, table, blobs = setup(tmp_path)
    a = QualifiedFrameSession(enc, table, blobs(((0, 1), (2, 1))))
    b = QualifiedFrameSession(enc, table, blobs(((2, 0), (1, 0))))
    la, lb = a.lease, b.lease
    assert la.source_owner == lb.source_owner and la.epoch == lb.epoch and la.session != lb.session
    assert a.read(0, expected=la).token_ids == (0, 1)
    assert b.read(0, expected=lb).token_ids == (2, 0)
    for wrong in (lb, replace(la, epoch=True), replace(la, execution_permitted=True)):
        with pytest.raises(ValueError): a.read(0, expected=wrong)
        with pytest.raises(ValueError): a.revise(enc, expected=wrong)
        with pytest.raises(ValueError): a.snapshot(expected=wrong)
    for wrong in (True, False, 0., np.int64(0), -1, 2):
        with pytest.raises(ValueError): a.read(wrong, expected=la)
    assert a.lease == la and b.lease == lb

def test_epoch_reversion_cannot_revive_foreign_or_retired_handles(tmp_path):
    enc, table, blobs = setup(tmp_path)
    a = QualifiedFrameSession(enc, table, blobs(((0,1,2), (3,4,0), (5,5,4))))
    initial = a.lease
    stock = enc.hashed_sdr.export_state_dict()
    enc.hashed_sdr.micro_weights.fill_(.5)
    current, r = a.revise(enc, expected=initial)
    assert r.retired_ids and 0 in r.active_ids
    with pytest.raises(ValueError): a.read(0, expected=initial)
    enc.hashed_sdr.load_state_dict(stock)
    last, q = a.revise(enc, expected=current)
    assert last.source_owner == initial.source_owner and last.epoch == 2 and last.session == initial.session
    assert q.active_ids == r.active_ids
    assert a.read(0, expected=last).token_ids == (0,1,2)
    for ident in r.retired_ids:
        with pytest.raises(ValueError): a.read(ident, expected=last)
    for old in (initial,current):
        with pytest.raises(ValueError): a.revise(enc, expected=old)


def test_batch_preserves_order_duplicates_and_refuses_malformed_input(tmp_path):
    enc,table,blobs=setup(tmp_path)
    a=QualifiedFrameSession(enc,table,blobs(((0,1),(2,0),(1,2))))
    b=QualifiedFrameSession(enc,table,blobs(((1,1),(2,0),(1,2))))
    lease=a.lease
    got=a.read_batch((2,0,2,99),expected=lease,allow_missing=True)
    assert [None if r is None else r.token_ids for r in got]==[(1,2),(0,1),(1,2),None]
    with pytest.raises(ValueError):a.read_batch((2,99),expected=lease)
    with pytest.raises(ValueError):a.read_batch((2,True),expected=lease,allow_missing=True)
    with pytest.raises(ValueError):a.read_batch((2,0),expected=b.lease)
    with pytest.raises(ValueError):a.read_batch((2,0),expected=lease,allow_missing=1)
    old=lease;lease,_=a.revise(enc,expected=lease)
    with pytest.raises(ValueError):a.read_batch((0,),expected=old)
    assert a.read_batch((0,),expected=lease)[0].token_ids==(0,1)
