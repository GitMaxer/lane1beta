"""Independent historical byte-framing oracle and exact frozen supervision tests."""
from __future__ import annotations

from dataclasses import replace
import hashlib
import struct
from typing import Any
from unittest.mock import patch

import pytest
import torch

from ziwago.organism.trainer_handoff import HandoffError, data_sha256, _tensor_chunks, _CHUNK
from ziwago.cortex import trace_frozen_replay as fr

# Historical implementation copied from 7a83444; do not make this oracle use
# the optimized byte helper or string-key memo.
def _tensor_chunks_reference(tensor):
    # Keep logical row-major bytes and bounded host transfers. A large strided
    # view is traversed by first-axis slices instead of cloning it wholesale.
    if tensor.numel() == 0:
        return
    if tensor.is_contiguous() or tensor.numel() * tensor.element_size() <= _CHUNK:
        flat = tensor.reshape(-1)
        size = max(1, _CHUNK // tensor.element_size())
        for chunk in flat.split(size):
            yield chunk.detach().cpu().contiguous().view(torch.uint8).numpy()
    else:
        # Batch logical rows while keeping the same byte stream. Each packed
        # slice is at most _CHUNK bytes; a single larger row recurses as before.
        row_elements = tensor[0].numel()
        rows = max(1, _CHUNK // max(1, row_elements * tensor.element_size()))
        if rows > 1:
            for block in tensor.split(rows, dim=0):
                yield from _tensor_chunks_reference(block)
        else:
            for row in tensor:
                yield from _tensor_chunks_reference(row)


def _data_sha256_reference(value: Any, *, omit_paths=()) -> str:
    """Framed, typed logical digest of a data-only runtime tree or artifact.

    Tensor shape, dtype, ordered bytes, signed zeros and floating bit patterns
    are included; device/location and Python pointer identities are not. The
    production runtime snapshot defines the coverage (e.g. transient callbacks
    are outside it). Omitted fields use a marker, not arbitrary string filters.
    """
    omitted = {tuple(p) for p in omit_paths}
    seen_omissions = set()
    tensor_hashes = {}
    def put(h, tag, raw=b""):
        h.update(tag)
        h.update(struct.pack(">Q", len(raw)))
        h.update(raw)
    def visit(h, child, path, *, key=False):
        if not key and path in omitted:
            seen_omissions.add(path)
            if not isinstance(child, torch.Tensor):
                raise HandoffError(f"Omitted runtime path is not a tensor: {path!r}")
            put(h, b"x")
        elif child is None:
            put(h, b"n")
        elif type(child) is bool:
            put(h, b"b", b"1" if child else b"0")
        elif type(child) is int:
            put(h, b"i", str(child).encode("ascii"))
        elif type(child) is float:
            put(h, b"f", struct.pack(">d", child))
        elif isinstance(child, str):
            put(h, b"s", child.encode("utf-8"))
        elif isinstance(child, bytes):
            put(h, b"y", child)
        elif isinstance(child, torch.Tensor) and not key:
            if child.layout != torch.strided or child.is_quantized:
                raise HandoffError("Only dense native runtime tensors can be fingerprinted")
            digest = tensor_hashes.get(id(child))
            if digest is None:
                inner = hashlib.sha256()
                for chunk in _tensor_chunks_reference(child):
                    inner.update(memoryview(chunk))
                digest = inner.digest()
                tensor_hashes[id(child)] = digest
            put(h, b"t", str((str(child.dtype), tuple(child.shape))).encode("ascii") + b"\0" + digest)
        elif isinstance(child, tuple) or (not key and isinstance(child, list)):
            put(h, b"q" if isinstance(child, tuple) else b"l", struct.pack(">Q", len(child)))
            for i, element in enumerate(child):
                visit(h, element, path + (i,), key=key)
        elif isinstance(child, dict) and not key:
            put(h, b"d", struct.pack(">Q", len(child)))
            keys = []
            for k in child:
                kh = hashlib.sha256()
                visit(kh, k, (), key=True)
                keys.append((kh.digest(), k))
            for _, k in sorted(keys, key=lambda pair: pair[0]):
                visit(h, k, (), key=True)
                visit(h, child[k], path + (k,))
        else:
            raise HandoffError(f"Unsupported runtime data type at {path!r}: {type(child).__name__}")
    digest = hashlib.sha256(b"ziwago.trainer-handoff.data.v1\0")
    visit(digest, value, ())
    if seen_omissions != omitted:
        raise HandoffError("Not every declared module tensor exists in the exact runtime snapshot")
    return digest.hexdigest()




def _chunk_bytes(fn,t):
    return [bytes(memoryview(chunk)) for chunk in fn(t)]


@pytest.mark.parametrize('dtype', [torch.bool,torch.uint8,torch.int8,torch.int16,torch.int32,
    torch.int64,torch.float16,torch.bfloat16,torch.float32,torch.float64,torch.complex64,torch.complex128])
def test_exact_byte_stream_small_and_strided_dtypes(dtype):
    raw=torch.arange(15).reshape(3,5).to(dtype)
    if dtype.is_complex: raw=raw+1j*raw
    for t in (raw,raw.T,raw[1,2],raw[:,::2],raw[:0]):
        assert _chunk_bytes(_tensor_chunks,t)==_chunk_bytes(_tensor_chunks_reference,t)
        assert data_sha256(t)==_data_sha256_reference(t)


def test_exact_bounded_large_cpu_chunks_contiguous_and_packed_strides():
    raw=torch.arange(2051*1025,dtype=torch.float32).reshape(2051,1025)
    raw.view(torch.int32)[0,0]=-2147483648
    raw.view(torch.int32)[0,1]=0x7FC01234
    for t in (raw,raw.T,raw[1:,:],raw[:,::2]):
        ref,got=_chunk_bytes(_tensor_chunks_reference,t),_chunk_bytes(_tensor_chunks,t)
        assert ref==got and max(map(len,got))<=_CHUNK
        assert sum(map(len,got))==t.numel()*t.element_size()
        assert data_sha256(t)==_data_sha256_reference(t)


def test_digest_raw_sign_nan_payload_and_independent_mutation():
    t=torch.tensor([-0.,float('nan'),1.],dtype=torch.float32)
    t.view(torch.int32)[1]=0x7FC01234
    pre=data_sha256(t)
    assert pre==_data_sha256_reference(t)
    t.view(torch.int32)[0]=0
    assert data_sha256(t)!=pre
    pre=data_sha256(t)
    t.view(torch.int32)[1]=0x7FC05678
    assert data_sha256(t)!=pre
    assert data_sha256(t)==_data_sha256_reference(t)


def test_nested_framing_omissions_aliases_and_typed_dict_keys():
    w=torch.tensor([1.,-0.,float('nan')])
    state={'same': [{'same':w,'inner':{0.0:'a',True:'b'}},
                    {'same':w,'inner':{-0.0:'a',1:'b'}}],
           'wide':{('same',1):b'bytes',None:False,17:'same',b'same':1.2},
           'omit':{'same':w},'mixed':{('prefix',-0.): 'v'}}
    for omit in ((),(('omit','same'),), (('same',0,'same'),('omit','same'))):
        assert data_sha256(state,omit_paths=omit)==_data_sha256_reference(state,omit_paths=omit)
    assert data_sha256(state)!=data_sha256(state,omit_paths=(('omit','same'),))
    reordered=dict(reversed(list(state.items())))
    assert data_sha256(reordered)==data_sha256(state)
    for bad in ((('missing',),),(('wide',),)):
        with pytest.raises(HandoffError) as a: _data_sha256_reference(state,omit_paths=bad)
        with pytest.raises(HandoffError) as b: data_sha256(state,omit_paths=bad)
        assert str(a.value)==str(b.value)


def test_metadata_key_cache_bound_and_exact_distinction_for_subclasses():
    class EncodedKey(str):
        def encode(self,*a,**k): return b'other'
    # More than the 4096-entry cache bound; subclasses and integer/float keys
    # must keep original framing rather than collide in a convenience cache.
    state=[{f'key{i}':i,'same':{('k',True):None}} for i in range(4200)]
    state.extend([{'name':1},{EncodedKey('name'):1}])
    assert data_sha256(state)==_data_sha256_reference(state)
    assert data_sha256(state[-2])!=data_sha256(state[-1])


def test_digest_unsupported_matches_historical_oracle_and_conj_is_logical():
    g=torch.tensor([1+2j]).conj()
    sparse=torch.eye(3).to_sparse()
    quant=torch.quantize_per_tensor(torch.ones(3),.1,0,torch.qint8)
    # R16: pure lazy conjugate has the same logical bytes as its explicit
    # materialization. Historical dtype bitcast error was the defect.
    assert data_sha256(g)==_data_sha256_reference(g.resolve_conj())
    for value in (sparse,quant,{'bad':object()}):
        try: expected=_data_sha256_reference(value)
        except Exception as exc:
            with pytest.raises(type(exc)) as got: data_sha256(value)
            assert str(got.value)==str(exc)
        else: assert data_sha256(value)==expected


def test_real_runtime_export_full_and_omission_sha_unchanged():
    from test_v19_spiking_language import tiny_core
    from ziwago.organism.native_slot_bundle import _inventory
    core=tiny_core()
    try:
        core.spiking_language_loop.ensure_tokens([31,2,0,1])
        _,paths,_,_,_=_inventory(core)
        state=core.export_runtime_state()
        before=_data_sha256_reference(state)
        assert data_sha256(state)==before
        assert data_sha256(state,omit_paths=paths.values())==_data_sha256_reference(state,omit_paths=paths.values())
        assert data_sha256(core.export_runtime_state())==before
    finally:core.close()


def _compare_columns(t,mask,mapping):
    a=fr._native_columns_reference(t,mask,t.shape,mapping,t.device,'cpu')
    b=fr._native_columns(t,mask,t.shape,mapping,t.device,'cpu')
    assert a.dtype==b.dtype and a.shape==b.shape and a.stride()==b.stride()
    assert torch.equal(a,b)
    return b


@pytest.mark.parametrize('shape', [(2048,),(2048,8),(3,12)])
def test_batched_column_conversion_sparse_ids_and_mask_order(shape):
    gen=torch.Generator().manual_seed(971)
    ids=torch.tensor([90001,9,301,7,2],dtype=torch.long)
    x=ids[torch.randint(len(ids),shape,generator=gen)]
    mask=torch.rand(shape,generator=gen)>.45
    # Invalid masked values must never be looked up, including noncontiguous tensors.
    x[~mask]=-1000001
    mapping={90001:4,9:1,301:3,7:0,2:2}
    if x.ndim==2: x,mask=x.T,mask.T
    got=_compare_columns(x,mask,mapping)
    assert got[~mask].count_nonzero()==0
    assert torch.equal(got[mask],torch.tensor([mapping[int(v)] for v in x[mask]]))
    _compare_columns(x,torch.zeros_like(mask),{})


def test_supervision_error_and_unusual_mapping_fallback():
    x=torch.tensor([[7,88],[2,9]])
    mask=torch.tensor([[True,False],[True,True]])
    for mapping in ({7:False,2:3,9:1},{7:1.75,2:3,9:1},{7:1<<80,2:3,9:1},
                    {7:1,2:3},{7:1,2:None,9:3}):
        try: _compare_columns(x,mask,mapping)
        except Exception as exc:
            for f in (fr._native_columns_reference,fr._native_columns):
                with pytest.raises(type(exc)) as got:
                    f(x,mask,x.shape,mapping,x.device,'cpu')
                assert str(got.value)==str(exc)
    for type_bad in (x.float(), x.reshape(-1)):
        for f in (fr._native_columns_reference,fr._native_columns):
            with pytest.raises(ValueError,match='Invalid native token supervision'):
                f(type_bad,mask,x.shape,{},x.device,'cpu')


def test_actual_frozen_replay_prepare_complete_tuple_and_state_identity():
    from test_v19_spiking_language import tiny_core
    from test_trace_frozen_replay import batch
    core=tiny_core()
    try:
        loop=core.spiking_language_loop;loop.ensure_tokens([31,2,0,1])
        captured=batch('case')
        captured=replace(captured,foils=torch.tensor([[1,-999],[0,2],[0,31]]),
                         foil_mask=torch.tensor([[True,False],[True,True],[True,True]]))
        before_state=data_sha256(core.export_runtime_state())
        before_capture=data_sha256(fr._payload(captured))
        with patch.object(fr,'_native_columns',fr._native_columns_reference):
            old=fr._prepare(captured,loop,'cpu')
        new=fr._prepare(captured,loop,'cpu')
        assert all(torch.equal(a,b) for a,b in zip(old,new))
        assert new[1].tolist()==[loop.token_to_col[t] for t in (0,1,2)]
        assert data_sha256(core.export_runtime_state())==before_state
        assert data_sha256(fr._payload(captured))==before_capture
    finally:core.close()


@pytest.mark.parametrize('count,ticks',[(1,0),(7,4),(2048,16),(2,150000)])
def test_tick_metadata_exact_padding_and_bounded_fallback(count,ticks):
    from types import SimpleNamespace
    from ziwago.cognition.language.trace_capture import _tick_matrices,_tick_matrices_reference
    rows=[]
    for i in range(count):
        n=i%(min(ticks,16)+1)
        rows.append(SimpleNamespace(tick_ids=tuple(range(i,i+n)),
            winning=tuple(j%2==0 for j in range(n)),grounded=tuple(j%3==0 for j in range(n))))
    if count==2 and ticks==150000:
        # Cross the bounded Python padding threshold without excessive allocation.
        rows[1].tick_ids=tuple(range(3));rows[1].winning=(True,False,True);rows[1].grounded=(True,True,True)
    old,new=_tick_matrices_reference(rows,ticks),_tick_matrices(rows,ticks)
    assert all(torch.equal(x,y) and x.dtype==y.dtype and x.shape==y.shape for x,y in zip(old,new))


def test_tick_metadata_unusual_rows_preserve_exact_errors_and_conversions():
    from types import SimpleNamespace
    from ziwago.cognition.language.trace_capture import _tick_matrices,_tick_matrices_reference
    for a,b,c in (((0,1),(True,),(True,True)),((0,1),(1,0),(0,1)),
        ((1<<80,),(True,),(True,)),([1,2],[True,False],[True,True]),
        ((2.5,),(True,),(False,)),((1,),(),(True,))):
        rows=[SimpleNamespace(tick_ids=a,winning=b,grounded=c)]
        try: old=_tick_matrices_reference(rows,len(a))
        except Exception as exc:
            with pytest.raises(type(exc)) as got: _tick_matrices(rows,len(a))
            assert str(got.value)==str(exc)
        else:
            new=_tick_matrices(rows,len(a));assert all(torch.equal(x,y) for x,y in zip(old,new))


from test_trace_first_trainer import tiny, _encode


def test_native_repeated_capture_receipt_is_exact_under_batched_tick_metadata(tiny,monkeypatch,tmp_path):
    import copy
    from ziwago.app import tokenizer
    from ziwago.cognition.language import trace_capture as tc
    from ziwago.organism.native_replay_capture import NativeReplayCase,capture_native_replay_cases
    from ziwago.organism.trace_anchor import save_trace_anchor
    from ziwago.organism.native_slot_bundle import export_native_bundle
    vocab={' '+w:_encode(w)[0] for w in ['What','neurons','integrate','sensory','signals']}
    monkeypatch.setattr(tokenizer,'_WORKER_VOCAB',vocab)
    monkeypatch.setattr(tokenizer,'_WORKER_MERGES',{})
    monkeypatch.setattr(tokenizer,'_WORKER_CACHE',{})
    del tiny.encode_text
    cfg=copy.deepcopy(tiny.life.cfg);cfg.language_full_window=True;cfg.ticks_per_token=2
    tiny.enable_integrated_organism(cfg)
    tiny.encode_text('neurons integrate')
    p=tmp_path/'anchor.pt';r=save_trace_anchor(tiny,p)
    before=export_native_bundle(tiny)['export_sha256']
    cases=[NativeReplayCase('a','A','What neurons','neurons integrate',('neurons integrate',)),
           NativeReplayCase('b','B','What sensory','sensory signals',('sensory signals',))]
    opts=dict(anchor_path=p,anchor_receipt=r,max_positions=6,max_seconds=120.,max_physical_ticks=100,
              disposable=True,capture_zones=True,verify_destination_support=True)
    with patch.object(tc,'_tick_matrices',tc._tick_matrices_reference):
        b0,r0=capture_native_replay_cases(tiny,cases,**opts)
    b1,r1=capture_native_replay_cases(tiny,cases,**opts)
    assert data_sha256(fr._payload(b0))==data_sha256(fr._payload(b1))
    assert data_sha256({k:v for k,v in r0.items() if k!='capture_seconds_including_preflight'})==data_sha256({k:v for k,v in r1.items() if k!='capture_seconds_including_preflight'})
    assert export_native_bundle(tiny)['export_sha256']==before
    assert ' sensory' not in tokenizer._WORKER_CACHE
    assert '_event_code' not in vars(tiny.spiking_language_loop)
    assert 'cortical_features' not in vars(tiny.spiking_language_loop)
