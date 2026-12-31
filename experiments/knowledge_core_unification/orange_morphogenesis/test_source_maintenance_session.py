import json,numpy as np,pytest
torch=pytest.importorskip('torch')
from ziwago.core.sdr import CompositionalVSABPEEncoder
from .hmt_prefix_composer import HMTPrefixComposer,generation
from .ordered_frame_archive import OrderedFrameStore
from .source_maintenance_transaction import source_pin
from .source_maintenance_session import SourceMaintenanceSession

def test_exact_reversion_never_revives_live_tombstone(tmp_path):
    p=tmp_path/'vocab.json';p.write_text(json.dumps({'a':0,'b':1,'c':2,'ab':3,'abc':4,'bc':5}));m=tmp_path/'merges.txt';m.write_text('#version: 0.2\na b\nab c\nb c\n');enc=CompositionalVSABPEEncoder(str(p),str(m),n_base=3);ids=tuple(range(enc.vocab_size));table,_=HMTPrefixComposer(enc).compile(ids);old=OrderedFrameStore(table,source_generation=source_pin(generation(enc)));frames=[old.encode(t,expected_source=old.source,expected_owner=old.owner)for t in ((0,1,2),(3,4,0),(5,5,4))];s=SourceMaintenanceSession(enc,table,frames,cache_cells=True);initial=s.state;stock=enc.hashed_sdr.export_state_dict();enc.hashed_sdr.micro_weights.fill_(.5);r=s.update(enc,expected_epoch=initial.epoch,expected_owner=initial.owner);assert r.retired_ids and 0 in r.active_ids
    enc.hashed_sdr.load_state_dict(stock);q=s.update(enc,expected_epoch=r.epoch,expected_owner=r.owner);assert q.owner==initial.owner and q.epoch==2 and q.active_ids==r.active_ids
    for retired in r.retired_ids:
        with pytest.raises(ValueError):s.decode_active(retired,expected_epoch=q.epoch,expected_owner=q.owner)
    with pytest.raises(ValueError):s.decode_active(0,expected_epoch=0,expected_owner=initial.owner)
    assert s.decode_active(0,expected_epoch=2,expected_owner=q.owner).token_ids==(0,1,2)
