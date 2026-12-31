import numpy as np
from ziwago.core import harmonic_microzones as h
from .ordered_frame_archive import OrderedFrameStore,rebind
from .frame_revision_index import FrameRevisionIndex

def test_exact_batch_revision_removed_inventory_and_alias():
    B=h._canonical_bins(np.arange(160).reshape(4,8,5)%256);B[1]=B[0];old=OrderedFrameStore(h.NativeMicrozoneTable((1,2,3,4),B,h.encode(B)),source_generation='a'*64);ka=dict(expected_source=old.source,expected_owner=old.owner)
    frames=[(1,2,1),(3,1),(4,2)];blobs=[old.encode(x,**ka)for x in frames];index=FrameRevisionIndex(old,blobs,**ka)
    C=B[[0,1,2]].copy();C[2,0]=np.array([201,202,203,204,205]);new=OrderedFrameStore(h.NativeMicrozoneTable((1,2,3),C,h.encode(C)),source_generation='b'*64);kb=dict(expected_source=new.source,expected_owner=new.owner)
    r=index.revise(new,expected_new_source=new.source,expected_new_owner=new.owner);assert r.affected==(1,2)and r.changed_rows==2 and r.rebound[1:]==(None,None)
    assert r.rebound[0]==rebind(blobs[0],old,new,expected_old_source=old.source,expected_old_owner=old.owner,expected_new_source=new.source,expected_new_owner=new.owner);assert new.decode(r.rebound[0],**kb).token_ids==frames[0]
