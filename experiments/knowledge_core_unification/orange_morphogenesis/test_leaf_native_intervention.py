import json
from pathlib import Path
import pytest
import numpy as np
pytest.importorskip('torch')
from ziwago.core.sdr import CompositionalVSABPEEncoder
from ziwago.core import native_causal_resonance as h
from .test_source_bound_leaf_operator import rows
from .source_bound_leaf_operator import SourceBoundLeafOperator
from .leaf_native_intervention import propose,verify

def test_exact_receipt_plane_projection_and_revocation(tmp_path):
    (tmp_path/'vocab.json').write_text(json.dumps({str(i):i for i in range(64)}));(tmp_path/'merges.txt').write_text('#version: 0.2\n')
    e=CompositionalVSABPEEncoder(str(tmp_path/'vocab.json'),str(tmp_path/'merges.txt'),n_base=64)
    o=SourceBoundLeafOperator(rows());g=h.a.HarmonicGeometry.fixed();r=h.build_receiver(g,e.w_proj.numpy(),owner='actual-test',zones=(0,1)*4);x=(50,7);receipt=o.receipt('plural',x,expected_owner=o.owner,expected_generation=o.generation('plural'));p=propose(o,receipt,x,e,r,source_tick=123,max_native_norm=.02)
    assert p is not None and verify(p,o,x,e,r,source_tick=123) and not verify(p,o,x,e,r,source_tick=124);assert np.linalg.norm(p.action.native_delta)<=.02+1e-12
    source=rows()[4];o.withdraw(source.source,expected_owner=o.owner,expected_source_pin=source.pin,expected_generation=receipt.generation);assert not verify(p,o,x,e,r,source_tick=123)
    with pytest.raises(ValueError):propose(o,receipt,x,e,r,source_tick=123,max_native_norm=.02)
