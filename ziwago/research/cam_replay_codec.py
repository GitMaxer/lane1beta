"""Lossless block codec for actual native historical event replay.
No quantization, learned reconstruction, physical replay or native training.
The live owner stores only a bounded data-only frame; decode requires exact
independent logical bank identity and the native receipt validation.
"""
from __future__ import annotations

import gc
import sys
import weakref
import numpy as np
import torch

from .cam_episode_frames import seal_frame,open_frame,_frame_raw_size
from .cam_packed_episode import _tree_shallow_bytes

_FORMAT="cam.event-replay-block.v1"
_TENSOR_FORMAT="cam.event-replay-block.uint8.v1"
_MAX_ROWS=128
_MAX_FEATURES=8192
_MAX_RAW=8*1024*1024
_MODES=("raw","byte-plane","xor-byte-plane")


def _matrix_bytes(matrix,mode):
    a=matrix.view(np.uint8).reshape(matrix.shape[0],matrix.shape[1],4)
    if mode=="raw":return a.tobytes()
    if mode=="xor-byte-plane":
        z=a.copy();z[1:]=np.bitwise_xor(a[1:],a[:-1]);a=z
    return np.ascontiguousarray(a.transpose(2,0,1)).tobytes()


def _restore_matrix(raw,n,d,mode):
    if type(raw) is not bytes or len(raw)!=n*d*4 or mode not in _MODES:
        raise ValueError("Invalid native replay feature payload")
    a=np.frombuffer(raw,dtype=np.uint8)
    if mode=="raw":a=a.reshape(n,d,4).copy()
    else:
        a=np.ascontiguousarray(a.reshape(4,n,d).transpose(1,2,0))
        if mode=="xor-byte-plane":a=np.bitwise_xor.accumulate(a,axis=0)
    return torch.from_numpy(a.view("<f4").reshape(n,d))


def frame_payload_bytes(encoded):
    """Data-only frame may be native uint8 storage or original byte string."""
    if type(encoded) is not dict:raise ValueError("Invalid native replay frame owner")
    frame=encoded.get("frame")
    if encoded.get("format")==_TENSOR_FORMAT:
        if (type(frame) is not torch.Tensor or frame.device.type!="cpu" or frame.dtype!=torch.uint8
            or frame.ndim!=1 or not frame.is_contiguous() or frame.requires_grad or frame.storage_offset()!=0
            or not 6<=frame.numel()<=_MAX_RAW+5 or frame.untyped_storage().nbytes()!=frame.numel()):
            raise ValueError("Invalid native replay uint8 storage")
        return frame.numpy().tobytes()
    if encoded.get("format")==_FORMAT and type(frame) is bytes:
        return frame
    raise ValueError("Invalid native replay frame storage format")


def decode_event_bank(encoded,*,expected_sha256):
    from ziwago.organism.trainer_handoff import data_sha256
    if (sys.byteorder!="little" or type(encoded) is not dict or set(encoded)!={"format","logical_sha256","frame"}
        or encoded["format"] not in (_FORMAT,_TENSOR_FORMAT) or encoded["logical_sha256"]!=expected_sha256
        or type(expected_sha256) is not str or len(expected_sha256)!=64):
        raise ValueError("Invalid bounded exact replay frame")
    frame=frame_payload_bytes(encoded)
    if _frame_raw_size(frame)>_MAX_RAW:raise ValueError("Replay frame raw bound")
    block=open_frame(frame)
    if type(block) is not dict or set(block)!={"mode","shape","metadata","features"}:
        raise ValueError("Invalid replay block schema")
    shape=block["shape"]
    if (type(shape) is not list or len(shape)!=2 or any(type(x) is not int for x in shape)
        or not 1<=shape[0]<=_MAX_ROWS or not 1<=shape[1]<=_MAX_FEATURES or shape[0]*shape[1]*4>_MAX_RAW):
        raise ValueError("Replay block shape bound")
    n,d=shape;metadata=block["metadata"]
    if type(metadata) is not list or len(metadata)!=n or any(type(r) is not dict or "feature" in r for r in metadata):
        raise ValueError("Replay block metadata count/schema")
    matrix=_restore_matrix(block["features"],n,d,block["mode"])
    decoded=[{**row,"feature":matrix[i].clone()} for i,row in enumerate(metadata)]
    if not bool(torch.isfinite(matrix).all()) or data_sha256(decoded)!=expected_sha256:
        raise ValueError("Replay block logical digest mismatch")
    return decoded


def encode_event_bank(bank,*,expected_sha256,storage_format="bytes"):
    from ziwago.organism.trainer_handoff import data_sha256
    if storage_format not in ("bytes","uint8") or sys.byteorder!="little" or type(bank) is not list or not 1<=len(bank)<=_MAX_ROWS or data_sha256(bank)!=expected_sha256:
        raise ValueError("Exact bounded dense observed replay bank")
    features=[r["feature"] for r in bank]
    if any(type(x) is not torch.Tensor or x.device.type!="cpu" or x.dtype!=torch.float32 or x.ndim!=1
           or x.shape!=features[0].shape or not 1<=x.numel()<=_MAX_FEATURES or not bool(torch.isfinite(x).all()) for x in features):
        raise ValueError("Replay block requires matching finite CPU FP32")
    x=torch.stack(features).numpy();metadata=[{k:v for k,v in row.items() if k!="feature"} for row in bank]
    candidates={}
    for mode in _MODES:
        frame=seal_frame(dict(mode=mode,shape=list(x.shape),metadata=metadata,features=_matrix_bytes(x,mode)))
        if _frame_raw_size(frame)>_MAX_RAW:raise ValueError("Replay frame raw bound")
        candidates[mode]=frame
    best=min(candidates,key=lambda k:len(candidates[k]))
    frame=candidates[best]
    if storage_format=="uint8":frame=torch.frombuffer(bytearray(frame),dtype=torch.uint8)
    encoded=dict(format=_FORMAT if storage_format=="bytes" else _TENSOR_FORMAT,logical_sha256=expected_sha256,frame=frame)
    decode_event_bank(encoded,expected_sha256=expected_sha256)
    return encoded,dict(codec=best,storage_format=storage_format,candidate_frame_sizes={k:len(v) for k,v in candidates.items()},feature_bytes=x.nbytes)


def resolve_event_bank(loop,source,owner_bank,expected):
    from .cam_projector_replay import _validate_bank
    bank=decode_event_bank(owner_bank,expected_sha256=expected) if type(owner_bank) is dict else owner_bank
    _validate_bank(loop,source,bank,expected)
    return bank


def pack_native_replay_bank(core,*,expected_sha256,anchor_sha256,source_sha256,storage_format="bytes",disposable=False):
    from .cam_stepwise import _identity
    from .cam_projector_replay import _validate_bank,_SCOPE as capture
    from .cam_mistake_projector import _SCOPE as mistake
    from .cam_meta_projector import _SCOPE as meta
    from .cam_axis_credit import _SCOPE as axis
    from ziwago.organism.trainer_handoff import runtime_source_sha256,data_sha256
    from ziwago.cortex.spiking_language import require_quiescent_prediction_credit
    loop=core.spiking_language_loop;old=getattr(loop,"cam_event_replay_bank",None)
    if (disposable is not True or any(x.get() is not None for x in (capture,mistake,meta,axis)) or type(old) is not list
        or _identity(core)!=anchor_sha256 or runtime_source_sha256()!=source_sha256 or core.life.training_active or core._evaluation_depth):
        raise ValueError("Exact idle disposable dense replay owner required")
    require_quiescent_prediction_credit(loop,"native replay storage pack")
    _validate_bank(loop,source_sha256,old,expected_sha256)
    refs=[weakref.ref(r["feature"]) for r in old]
    storages={r["feature"].untyped_storage().data_ptr():r["feature"].untyped_storage().nbytes() for r in old}
    dense=_tree_shallow_bytes(old)+sum(storages.values())
    encoded,receipt=encode_event_bank(old,expected_sha256=expected_sha256,storage_format=storage_format)
    packed=_tree_shallow_bytes(encoded)+(encoded["frame"].untyped_storage().nbytes() if storage_format=="uint8" else 0)
    if packed>=dense:raise ValueError("Replay owner block is not smaller")
    state=core.export_runtime_state();state["spiking_language_loop"].pop("cam_event_replay_bank")
    other=data_sha256(state);del state
    loop.cam_event_replay_bank=encoded
    state=core.export_runtime_state();state["spiking_language_loop"].pop("cam_event_replay_bank")
    if data_sha256(state)!=other:
        loop.cam_event_replay_bank=old
        raise RuntimeError("Replay compression modified non-bank owner")
    del old;gc.collect()
    return {**receipt,"records":len(refs),"released_feature_tensors":sum(r() is None for r in refs),
        "dense_accounted_bytes":dense,"packed_accounted_bytes":packed,"packed_sha256":data_sha256(encoded),
        "logical_sha256":expected_sha256,"protected_exact":True}
