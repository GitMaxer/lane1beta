from dataclasses import replace
import numpy as np
import pytest
from ziwago.core import harmonic_microzones as h
from .harmonic_sparse_postings import HarmonicSparsePostings
from .harmonic_address_palette import HarmonicAddressPalette
from .harmonic_palette_postings import HarmonicPalettePostings
from .adaptive_weighted_postings import prepare,scores,topk,verify
from .ordered_weighted_postings import scores as old

def test_exact_all_strategies_prepared_query_tamper():
    bins=h._canonical_bins(np.arange(400).reshape(10,8,5)%256);t=h.NativeMicrozoneTable(tuple(range(10)),bins,h.encode(bins));source='a'*64;a=HarmonicSparsePostings(t,source_generation=source);pal=HarmonicAddressPalette(t,source_generation=source);blob,p,ad=pal.seal();b=HarmonicPalettePostings(pal,expected_archive=p,expected_address=ad,expected_source=source);q=prepare(bins[:3],1);truth=old(a,bins[:3],1,expected_index=a.pin(),expected_source=source)
    for i in(a,b):
        for strategy in ('dense','sparse','auto'):
            kw=dict(expected_index=i.pin(),expected_source=source,strategy=strategy);np.testing.assert_array_equal(scores(i,q,**kw),truth);r=topk(i,q,3,**kw);assert verify(r,i,q,**kw);assert not verify(r,i,prepare(bins[:3][::-1],1),**kw)
    with pytest.raises(ValueError):scores(a,replace(q,field=q.field+1),expected_index=a.pin(),expected_source=source)
