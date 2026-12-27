"""Exact-value codec fast path: immutable leaves never own tensor/RNG state."""
from collections import deque
from pathlib import Path
from types import SimpleNamespace
import struct

import pytest
import torch

from ziwago.cortex import moe_cortex as mc
from ziwago.organism.trainer_handoff import data_sha256


class _IntSubclass(int):
    pass


class _StrSubclass(str):
    pass


class _RecordingDict(dict):
    def __init__(self,*args):
        super().__init__(*args)
        self.observed=[]
    def get(self,k,*args):
        self.observed.append(k)
        return super().get(k,*args)


class _RecordingList(list):
    def __init__(self,*args):
        super().__init__(*args)
        self.observed=[]
    def __getitem__(self,k):
        self.observed.append(k)
        return super().__getitem__(k)


class _RecordingOwner(SimpleNamespace):
    def __getattribute__(self,k):
        if k in ('scalar','tensor'):
            super().__getattribute__('observed').append(k)
        return super().__getattribute__(k)


def test_exact_primitive_values_and_subclass_identity_preserved_across_containers():
    # Python signed zero and explicit NaN payload must never be recreated by
    # arithmetic or coerced across types.
    nan=struct.unpack('!d',bytes.fromhex('7ff800000000003a'))[0]
    subclass_i=_IntSubclass(7);subclass_i.extra='retained'
    subclass_s=_StrSubclass('x');subclass_s.extra='retained'
    leaves=(None,False,True,0,9,-0.0,nan,'text',b'\x00\xff',subclass_i,subclass_s)
    t=torch.tensor([-0.,float('nan'),1.])
    generator=torch.Generator().manual_seed(91)
    root=SimpleNamespace(
        data={'leaves':list(leaves),'tensor':t,'unserializable_callable':len},
        sequence=tuple(leaves), queue=deque([*leaves,t],maxlen=20),
        shared=t, gen=generator, gens=(generator,generator), path=Path('relative'),
        unordered={False,3,-2.,'z',b'a',None}, bounds=slice(None,5,2), dtype=torch.float32,
    )
    snap=mc.export_runtime_tree(root)
    attrs=snap['attributes']
    assert 'unserializable_callable' not in attrs['data']
    for actual,expected in zip(attrs['data']['leaves'],leaves): assert actual is expected
    assert attrs['data']['tensor'] is attrs['shared'] is attrs['queue']['__deque__'][-1]
    assert attrs['gen'] is attrs['gens']['items'][0] is attrs['gens']['items'][1]
    assert attrs['path']=={'__path__':'relative'}
    ordered=sorted(root.unordered,key=repr)
    assert attrs['unordered']=={'__sequence__':'set','items':ordered}
    for value,expected in zip(attrs['unordered']['items'],ordered): assert value is expected
    assert attrs['bounds']=={'__slice__':[None,5,2]}
    assert attrs['dtype']=={'__torch_type__':'torch.float32'}
    mc.validate_runtime_tree_data(snap)
    result=mc.load_runtime_tree(None,snap)
    for actual,expected in zip(result.data['leaves'],leaves): assert actual is expected
    for actual,expected in zip(result.sequence,leaves): assert actual is expected
    for actual,expected in zip(result.queue,leaves): assert actual is expected
    assert struct.pack('!d',result.sequence[5])==bytes.fromhex('8000000000000000')
    assert struct.pack('!d',result.sequence[6])==bytes.fromhex('7ff800000000003a')
    assert type(result.data['leaves'][9]) is _IntSubclass
    assert result.queue.maxlen==20 and result.path==Path('relative')
    assert result.unordered==root.unordered and result.bounds==root.bounds and result.dtype is torch.float32
    assert result.data['tensor'] is result.shared is result.queue[-1]
    assert data_sha256(result.shared)==data_sha256(t)
    assert result.gen is result.gens[0] is result.gens[1] and result.gen is not generator
    assert torch.equal(result.gen.get_state(),generator.get_state())


def test_current_custom_mapping_list_and_owner_getter_order_not_bypassed():
    current=_RecordingDict({'scalar':1,'seq':_RecordingList([0,torch.ones(2)])})
    sequence=current['seq'];saved={'scalar':2,'seq':[9,torch.zeros(2)]}
    out=mc.load_runtime_tree(current,saved)
    assert current.observed==['scalar','seq']
    assert sequence.observed==[0,1]
    assert out['scalar']==2 and out['seq'][0]==9 and torch.equal(out['seq'][1],torch.zeros(2))
    obj=_RecordingOwner(scalar=1,tensor=torch.ones(2),observed=[])
    encoded={'__object__':'types:SimpleNamespace','attributes':{'scalar':2,'tensor':torch.zeros(2)}}
    restored=mc.load_runtime_tree(obj,encoded)
    assert restored is obj and obj.observed==['scalar','tensor']
    assert obj.scalar==2 and torch.equal(obj.tensor,torch.zeros(2))


def test_leaf_root_preserves_overlap_and_generator_memo_admission(monkeypatch):
    called=[];original=mc._prepare_overlap_safe_sources
    def witness(current,state,memo):
        called.append((current,state));return original(current,state,memo)
    monkeypatch.setattr(mc,'_prepare_overlap_safe_sources',witness)
    current={'tensor':torch.zeros(2)}
    assert mc.load_runtime_tree(current,1,_reuse_current_tensors=True)==1
    assert called==[(current,1)]
    memo={};generators={}
    assert mc.load_runtime_tree(None,False,memo,_generator_memo=generators) is False
    assert memo[mc._RUNTIME_GENERATOR_MEMO] is generators


def test_primitive_siblings_do_not_hide_alias_overlap_or_version_guard():
    # Distinct overlapping views are actual restore sources; the preflight
    # must still observe every Tensor and clone swapped/overlapping sources.
    raw=torch.arange(10,dtype=torch.float32)
    left=raw[0:5];right=raw[2:7]
    old={'left':left,'middle':[0,1,2], 'right':right}
    new={'left':right,'middle':[4,5,6],'right':left}
    want_l=right.clone();want_r=left.clone()
    result=mc.load_runtime_tree(old,new,_reuse_current_tensors=True)
    assert torch.equal(result['left'],want_l) and torch.equal(result['right'],want_r)
    assert result['left'].untyped_storage().data_ptr()!=result['right'].untyped_storage().data_ptr()
    # Full light snapshot still aliases frozen >=1MiB owners, clones volatile
    # buffers and records exactly the frozen owner version in its receipt.
    frozen=torch.ones(512,512);volatile=torch.zeros_like(frozen)
    live=SimpleNamespace(frozen=frozen,volatile=volatile,side=list(range(24)),
                         evaluation_volatile_tensors=('volatile',))
    versions={}
    snap=mc.export_runtime_tree(live,reuse_tensors=True,_versions=versions)
    attrs=snap['attributes']
    assert attrs['frozen'] is frozen and attrs['volatile'] is not volatile
    assert versions=={id(frozen):(frozen,int(frozen._version))}
    volatile.add_(1.)
    mc.verify_runtime_tensor_versions(versions)
    frozen.add_(1.)
    with pytest.raises(RuntimeError,match='large tensor'):
        mc.verify_runtime_tensor_versions(versions)


def test_malformed_nested_object_reference_still_admitted_before_writes():
    encoded={'outer':[1,2,3,{'inner':{'__object_ref__':7}}]}
    with pytest.raises(ValueError,match=r'Unresolved runtime object reference at \$runtime.outer\[3\].inner'):
        mc.validate_runtime_tree_data(encoded)


def test_selective_paths_preserve_missing_sentinel_memo_and_leaf_assignment():
    t=torch.arange(5.)
    root=SimpleNamespace(a={'shared':t,'primitive':3}, b=t, gone='old')
    paths=[('a','primitive'),('a','shared'),('b',),('missing',)]
    snapshot=mc.export_runtime_paths(root,paths)
    snapshot['values'][0]=4
    assert snapshot['values'][1] is snapshot['values'][2]
    snapshot['values'][3]={'__runtime_path_missing__':True}
    root.missing='added after snapshot'
    root.a['primitive']=9
    root.a['shared'].fill_(6.)
    mc.load_runtime_paths(root,snapshot,reuse_current_tensors=True)
    assert root.a['primitive']==4 and root.a['shared'] is root.b
    assert torch.equal(root.b,torch.arange(5.)) and not hasattr(root,'missing')


def test_custom_metaclass_hash_or_equality_is_not_called_by_fast_leaf_admission():
    class NoHashEquality(type):
        def __hash__(cls):
            raise AssertionError('custom type hash must not be used by runtime codec')
        def __eq__(cls, other):
            raise AssertionError('custom type equality must not be used by runtime codec')

    class CustomInt(int, metaclass=NoHashEquality):
        pass

    leaf=CustomInt(17)
    leaf.extra='subclass preserved'
    current=SimpleNamespace(data=[leaf, {'x':leaf}], scalar=leaf)
    snapshot=mc.export_runtime_tree(current)
    mc.validate_runtime_tree_data(snapshot)
    assert list(mc._iter_runtime_tensors(snapshot))==[]
    restored=mc.load_runtime_tree(current,snapshot,_reuse_current_tensors=True)
    assert restored.data[0] is restored.data[1]['x'] is restored.scalar is leaf
    selective=mc.export_runtime_paths(restored,[('scalar',)])
    restored.scalar=1
    mc.load_runtime_paths(restored,selective)
    assert restored.scalar is leaf
