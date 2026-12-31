import json
import numpy as np
import pytest
torch=pytest.importorskip('torch')
from ziwago.core.sdr import CompositionalVSABPEEncoder
from .hmt_prefix_composer import HMTPrefixComposer
from .incremental_hmt_tail_refresh import TailRefreshIndex

def test_exact_refresh_and_static_guard(tmp_path):
    p=tmp_path/'vocab.json';p.write_text(json.dumps({'a':0,'b':1,'c':2,'ab':3,'abc':4,'bc':5}));m=tmp_path/'merges.txt';m.write_text('#version: 0.2\na b\nab c\nb c\n');enc=CompositionalVSABPEEncoder(str(p),str(m),n_base=3);ids=tuple(range(enc.vocab_size));table,_=HMTPrefixComposer(enc).compile(ids);index=TailRefreshIndex(enc,table,cache_cells=True);enc.hashed_sdr.encode_tokens(torch.tensor([0,1,2]),learn=True);fresh,receipt=index.refresh(enc,expected_source=index.source);direct,_=HMTPrefixComposer(enc).compile(ids);np.testing.assert_array_equal(fresh.bins,direct.bins);np.testing.assert_array_equal(fresh.coordinates,direct.coordinates);assert receipt.changed_weight_cells>0
    enc.w_proj[0,0]+=1
    with pytest.raises(ValueError):index.refresh(enc,expected_source=index.source)
