import json,numpy as np,pytest
torch=pytest.importorskip('torch')
from ziwago.core.sdr import CompositionalVSABPEEncoder
from .hmt_prefix_composer import HMTPrefixComposer,generation
from .ordered_frame_archive import OrderedFrameStore,rebind
from .source_maintenance_transaction import PreparedSourceMaintenance,source_pin

def test_exact_atomic_maintenance_and_static_refusal(tmp_path):
    p=tmp_path/'vocab.json';p.write_text(json.dumps({'a':0,'b':1,'c':2,'ab':3,'abc':4,'bc':5}));m=tmp_path/'merges.txt';m.write_text('#version: 0.2\na b\nab c\nb c\n');enc=CompositionalVSABPEEncoder(str(p),str(m),n_base=3);ids=tuple(range(enc.vocab_size));table,_=HMTPrefixComposer(enc).compile(ids);old=OrderedFrameStore(table,source_generation=source_pin(generation(enc)));frames=[old.encode(t,expected_source=old.source,expected_owner=old.owner)for t in ((0,1,2),(3,4,0),(5,5,4))];prepared=PreparedSourceMaintenance(enc,table,frames,cache_cells=True);enc.hashed_sdr.encode_tokens(torch.tensor([0,1,2]),learn=True);r=prepared.refresh(enc,expected_old_owner=old.owner);full,_=HMTPrefixComposer(enc).compile(ids);assert np.array_equal(r.table.bins,full.bins)and np.array_equal(r.table.coordinates,full.coordinates);assert r.store.source!=old.source and r.execution_permitted is False
    for b,new in zip(frames,r.frames.rebound):
        try:expected=rebind(b,old,r.store,expected_old_source=old.source,expected_old_owner=old.owner,expected_new_source=r.store.source,expected_new_owner=r.store.owner)
        except ValueError:expected=None
        assert expected==new
    enc.w_proj[0,0]+=1
    with pytest.raises(ValueError):prepared.refresh(enc,expected_old_owner=old.owner)
