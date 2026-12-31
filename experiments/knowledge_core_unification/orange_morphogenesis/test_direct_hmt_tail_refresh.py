import json,numpy as np,pytest
torch=pytest.importorskip('torch')
from ziwago.core.sdr import CompositionalVSABPEEncoder
from .hmt_prefix_composer import HMTPrefixComposer
from .incremental_hmt_tail_refresh import TailRefreshIndex
from .direct_hmt_tail_refresh import refresh_direct,refresh_auto

def test_cutoff_ties_use_native_and_exact():
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory()as d:
        p=Path(d)/'vocab.json';p.write_text(json.dumps({'a':0,'b':1,'c':2,'ab':3,'abc':4,'bc':5}));m=Path(d)/'merges.txt';m.write_text('#version: 0.2\na b\nab c\nb c\n');enc=CompositionalVSABPEEncoder(str(p),str(m),n_base=3);ids=tuple(range(enc.vocab_size));table,_=HMTPrefixComposer(enc).compile(ids);index=TailRefreshIndex(enc,table,cache_cells=True);enc.hashed_sdr.micro_weights.fill_(.5);x,r=refresh_direct(index,enc,expected_source=index.source);direct,_=HMTPrefixComposer(enc).compile(ids);assert r.tied_windows>0 and r.native_fallback_keys>0;np.testing.assert_array_equal(x.bins,direct.bins);np.testing.assert_array_equal(x.coordinates,direct.coordinates);z,mode=refresh_auto(index,enc,expected_source=index.source);assert mode['mode']=='canonical_native_dense_tail';np.testing.assert_array_equal(z.bins,direct.bins);np.testing.assert_array_equal(z.coordinates,direct.coordinates)
