"""One private before-image per overlapping saved owner, including real Flat restore."""
from types import SimpleNamespace
from unittest.mock import patch
import json
import random

import numpy as np
import pytest
import torch

from ziwago.cortex import moe_cortex as mc
from ziwago.organism.trainer_handoff import data_sha256


def count_clones(tensors):
    pointers={t.data_ptr():0 for t in tensors}
    original=torch.Tensor.clone
    def wrapped(t,*a,**kw):
        if t.data_ptr() in pointers:pointers[t.data_ptr()]+=1
        return original(t,*a,**kw)
    return pointers,patch.object(torch.Tensor,'clone',wrapped)


def test_runtime_overlap_clones_each_saved_owner_once_and_swaps_exact_bytes():
    a=torch.tensor([-0.,3.,float('nan')])
    a.view(torch.int32)[2]=0x7FC01234
    b=torch.arange(3,dtype=torch.float32)
    other=b.clone()
    current={'a':b,'b':a,'c':other,'d':other.clone()}
    saved={'a':a,'b':b,'c':b,'d':b}
    want=data_sha256(saved)
    counts,ctx=count_clones([a,b])
    with ctx:
        restored=mc.load_runtime_tree(current,saved,_reuse_current_tensors=True)
    assert data_sha256(restored)==want
    assert restored['a'] is b and restored['b'] is restored['c'] is restored['d'] is a
    assert counts=={a.data_ptr():1,b.data_ptr():1}
    assert int(b.view(torch.int32)[0])==-2147483648
    assert int(b.view(torch.int32)[2])==0x7FC01234


def test_overlap_views_distinct_saved_owners_not_collapsed():
    backing=torch.arange(8,dtype=torch.float32)
    a=backing[:4];b=backing[2:6]
    owner=SimpleNamespace(x=torch.zeros(4),y=a,z=b,p=torch.ones(4))
    # Two distinct saved views share storage but not identity; cannot collapse
    # their copies to one just because the storage base address is equal.
    saved={'x':a,'y':b,'z':a,'p':b}
    expected=data_sha256(saved)
    restored=mc.load_runtime_tree(vars(owner),saved,_reuse_current_tensors=True)
    assert data_sha256(restored)==expected
    assert restored['x'] is restored['z'] and restored['y'] is restored['p']
    assert restored['x'] is not restored['y']


def fixture():
    from test_v19_spiking_language import tiny_core
    random.seed(131);np.random.seed(131);torch.manual_seed(131)
    return tiny_core()


def prepare_swap(c,x,y,extra=3):
    c._night12_a=x
    c._night12_b=y
    c._night12_aliases=[y]*extra
    snapshot=c.export_runtime_state(reuse_tensors=True)
    assert snapshot['core']['_night12_a'] is x
    assert snapshot['core']['_night12_b'] is y
    assert all(t is y for t in snapshot['core']['_night12_aliases'])
    # Swap the destination storage, plus different current owners for repeated
    # saved source references. The source copy is necessary, not optional.
    c._night12_a=y
    c._night12_b=x
    c._night12_aliases=[torch.empty_like(y) for _ in range(extra)]
    return snapshot


@pytest.mark.parametrize('extra',[2,7])
def test_flat_lightweight_restore_overlap_clone_count(extra):
    c=fixture()
    x=torch.arange(262144,dtype=torch.float32);y=x+1
    snapshot=prepare_swap(c,x,y,extra)
    expected=data_sha256(snapshot)
    counts,ctx=count_clones([x,y])
    with ctx:
        c.load_runtime_state(snapshot,remove_missing_attributes=True,_transactional=False)
    assert data_sha256(c.export_runtime_state())==expected
    assert c._night12_a is y and c._night12_b is x
    assert all(t is x for t in c._night12_aliases)
    assert counts=={x.data_ptr():1,y.data_ptr():1}


def parity_receipt():
    c=fixture()
    x=torch.arange(262144,dtype=torch.float32);y=x+1
    snapshot=prepare_swap(c,x,y,7)
    expected=data_sha256(snapshot)
    versions=[x._version,y._version]
    counts,ctx=count_clones([x,y])
    with ctx:
        c.load_runtime_state(snapshot,remove_missing_attributes=True,_transactional=False)
    got=data_sha256(c.export_runtime_state())
    assert got==expected
    assert c._night12_a is y and c._night12_b is x
    assert all(t is x for t in c._night12_aliases)
    return dict(raw_sha=got,expected_sha=expected,alias_lengths=[1,8],
                tensor_version_delta=[x._version-versions[0],y._version-versions[1]],
                clones=[counts[x.data_ptr()],counts[y.data_ptr()]])


if __name__=='__main__':
    print(json.dumps(parity_receipt(),sort_keys=True))
