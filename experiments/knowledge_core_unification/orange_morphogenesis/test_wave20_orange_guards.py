import json
from dataclasses import replace
import numpy as np
import pytest
torch=pytest.importorskip('torch')
from ziwago.core import harmonic_microzones as h
from ziwago.core.sdr import CompositionalVSABPEEncoder
from .hmt_prefix_composer import HMTPrefixComposer,generation
from .incremental_hmt_tail_refresh import TailRefreshIndex
from .source_maintenance_session import SourceMaintenanceSession
from .source_maintenance_transaction import source_pin
from .ordered_frame_archive import OrderedFrameStore

def fixture(tmp_path):
    p=tmp_path/'vocab.json';p.write_text(json.dumps({'a':0,'b':1,'c':2,'ab':3,'abc':4,'bc':5}))
    m=tmp_path/'merges.txt';m.write_text('#version: 0.2\na b\nab c\nb c\n')
    enc=CompositionalVSABPEEncoder(str(p),str(m),n_base=3)
    table,_=HMTPrefixComposer(enc).compile(tuple(range(enc.vocab_size)))
    return enc,table

def test_full_static_source_and_coordinates_verified(tmp_path):
    enc,table=fixture(tmp_path)
    bad=table.bins.copy()
    # Modify a base address, not the native changing tail.
    bad[0,0]=np.sort((bad[0,0].astype(int)+1)%256)
    with pytest.raises(ValueError,match='source table differs'):
        TailRefreshIndex(enc,replace(table,bins=bad,coordinates=h.encode(bad,dtype=np.float32)))
    coords=table.coordinates.copy();coords[0,0,0]+=1
    with pytest.raises(ValueError,match='source table differs'):
        TailRefreshIndex(enc,replace(table,coordinates=coords))
    good=TailRefreshIndex(enc,table)
    with pytest.raises(AttributeError):
        good.table=replace(table,bins=bad)
    with pytest.raises(AttributeError):
        del good._sealed

def test_staged_frame_owner_integrity(tmp_path):
    enc,table=fixture(tmp_path)
    store=OrderedFrameStore(table,source_generation=source_pin(generation(enc)))
    frames=[store.encode((0,),expected_source=store.source,expected_owner=store.owner)]
    session=SourceMaintenanceSession(enc,table,frames)
    with pytest.raises(AttributeError):del session._revision._sealed
    with pytest.raises(ValueError):session.decode_active(False,expected_epoch=0,expected_owner=store.owner)
    result=session.update(enc,expected_epoch=0,expected_owner=store.owner)
    assert session.decode_active(0,expected_epoch=result.epoch,expected_owner=result.owner).token_ids==(0,)
    with pytest.raises(AttributeError):session._tail.source=()
