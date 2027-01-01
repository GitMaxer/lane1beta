import numpy as np
from ziwago.core import harmonic_microzones as h
from .ordered_frame_archive import OrderedFrameStore
from .frame_revision_index import FrameRevisionIndex
from .lean_frame_revision import LeanFrameRevision

def test_lean_matches_inverse_and_scan():
    B=h._canonical_bins(np.arange(160).reshape(4,8,5)%256);old=OrderedFrameStore(h.NativeMicrozoneTable((1,2,3,4),B,h.encode(B)),source_generation='a'*64);ka=dict(expected_source=old.source,expected_owner=old.owner);blobs=[old.encode(x,**ka)for x in [(1,2,1),(3,1),(4,2),(4,4,4,4)]];a=FrameRevisionIndex(old,blobs,**ka);l=LeanFrameRevision(old,blobs,**ka);C=B[[0,1,2]].copy();C[2,0]=np.array([201,202,203,204,205]);new=OrderedFrameStore(h.NativeMicrozoneTable((1,2,3),C,h.encode(C)),source_generation='b'*64);kw=dict(expected_new_source=new.source,expected_new_owner=new.owner)
    assert l.revise(new,**kw)==a.revise(new,**kw)==a.revise(new,**kw,strategy='scan');assert l.bytes()<a.bytes()
