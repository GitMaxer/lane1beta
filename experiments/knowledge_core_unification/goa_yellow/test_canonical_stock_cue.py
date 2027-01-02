"""Read-only existing HarmonicCode carrier conversion; no bank/physics."""
from dataclasses import replace
from hashlib import sha256
import struct
from types import SimpleNamespace
import numpy as np
import pytest
from .goa_native import canonical_stock_cue,cue_bytes
from ziwago.memory.native_knowledge_core import HarmonicCode,Layout

@pytest.mark.parametrize('layout',[Layout(),Layout((16,16,32),512)])
def test_exact_stock_role_bytes_and_signed_zero(layout):
    fields=[]
    for n in layout.roles:
        f=np.zeros(n,dtype='<f4');f[0]=1.;f[1]=-0.;fields.append(f)
    h=HarmonicCode(layout,tuple(fields))
    original=b''.join(f.tobytes()for f in h.fields)
    result=canonical_stock_cue(h,expected_fingerprint=h.fingerprint)
    assert result.stock_bytes==original
    assert result.fingerprint==sha256(original).hexdigest()==h.fingerprint
    assert result.input64==cue_bytes(result.coordinates)
    assert struct.pack('<64f',*result.coordinates)==original
    assert not result.identity_verified and not result.source_association_permitted and not result.execution_permitted
    assert b''.join(f.tobytes()for f in h.fields)==original
    # Equal canonical content, independently constructed object remains
    # geometrically admissible, but never proves actual source identity.
    other=HarmonicCode(layout,h.fields)
    assert other is not h
    assert canonical_stock_cue(other,expected_fingerprint=h.fingerprint)==result

def test_raw_sum_not_cue_stock_carrier_read_only():
    layout=Layout();raw=np.arange(1,65,dtype=np.float32)
    with pytest.raises(ValueError):cue_bytes(tuple(float(x)for x in raw))
    h=HarmonicCode.from_fields(layout,tuple(raw[s]for s in layout.slices[:3]))
    before=tuple(f.tobytes()for f in h.fields)
    converted=canonical_stock_cue(h,expected_fingerprint=h.fingerprint)
    assert converted.stock_bytes==b''.join(before)
    assert tuple(f.tobytes()for f in h.fields)==before

def test_foreign_or_mismatched_fingerprint_refuses():
    layout=Layout();h=HarmonicCode.from_fields(layout,tuple(np.ones(n)for n in layout.roles))
    for obj,expected in ((h,'0'*64),(h,None),(h,1),(SimpleNamespace(layout=layout,fields=h.fields,fingerprint=h.fingerprint),h.fingerprint),
                         (tuple(np.concatenate(h.fields)),h.fingerprint)):
        with pytest.raises(ValueError):canonical_stock_cue(obj,expected_fingerprint=expected)
    class ForeignSubclass(HarmonicCode):pass
    with pytest.raises(ValueError):canonical_stock_cue(ForeignSubclass(layout,h.fields),expected_fingerprint=h.fingerprint)

@pytest.mark.parametrize('invalid',('shape','dtype','writeable','nan','norm'))
def test_reflectively_changed_noncanonical_stock_fields_refuse(invalid):
    layout=Layout();h=HarmonicCode.from_fields(layout,tuple(np.ones(n)for n in layout.roles))
    f=h.fields[0].copy()
    if invalid=='shape':f=f[:-1]
    elif invalid=='dtype':f=f.astype(np.float64)
    elif invalid=='nan':f[0]=np.nan
    elif invalid=='norm':f*=.5
    if invalid!='writeable':f.flags.writeable=False
    object.__setattr__(h,'fields',(f,*h.fields[1:]))
    with pytest.raises(ValueError):canonical_stock_cue(h,expected_fingerprint='0'*64)
