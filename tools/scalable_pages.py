"""Opt-in immutable pages for the three column-aligned live dendritic banks.

The existing atomic live.pt is the commit point. Its page directory is a
required sibling. A failed save can leave unpublished pages but never
changes any page named by the previous commit.
"""
import hashlib
import os
import re
import uuid
import zlib

import numpy as np
import torch


BANKS = ("w_dend_out", "w_core_dend_out", "w_swr_dend_out")
FORMAT = "zsl-columns-fp32-1"


def _attrs(state):
    return state["runtime"]["core"]["dendritic_plateau_readout"]["attributes"]


def _directory(path):
    return path.with_name(path.name+".banks")


def _read(directory, digest, size):
    if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
        raise ValueError("Invalid bank page digest")
    file = directory / digest
    with file.open("rb") as f:
        # zlib's worst-case output fits below 2x for a full bank page.
        data = f.read(2*size)
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Corrupt bank page {digest}")
    stream = zlib.decompressobj()
    raw = stream.decompress(data, size+1)
    if len(raw) != size or not stream.eof or stream.unused_data or stream.unconsumed_tail:
        raise ValueError("Bank page length mismatch")
    return raw


def _store(directory, block, stats):
    data = zlib.compress(block.numpy(), level=1)
    digest = hashlib.sha256(data).hexdigest()
    file = directory / digest
    if file.exists():
        if file.stat().st_size != len(data) or file.read_bytes() != data:
            raise ValueError("Existing bank page data changed")
        stats["reused"] += 1
    else:
        temporary = directory / (uuid.uuid4().hex+".tmp")
        with temporary.open("xb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary, file)
        stats["new_bytes"] += len(data)
    return digest


def _layout(attrs, width):
    # Derive capacity from the active vocabulary, never from a saved allocation.
    if type(width) is not int or width <= 0 or type(attrs["d_dend"]) is not int or attrs["d_dend"] <= 0:
        raise ValueError("Invalid bank page dimensions")
    n = len(attrs["col_to_tok"])
    return int(attrs["d_dend"]), ((n+width-1)//width)*width


def _check_unshared(value, pointers):
    if isinstance(value, torch.Tensor):
        if value.numel() and value.untyped_storage().data_ptr() in pointers:
            raise ValueError("Cannot page a bank with an external storage alias")
    elif isinstance(value, (tuple, list, dict)):
        for item in (value.values() if isinstance(value, dict) else value):
            _check_unshared(item, pointers)


def pack(path, state, width):
    """Operate only on the newly exported data tree. Leave live tensors intact."""
    attrs = _attrs(state)
    height, capacity = _layout(attrs, width)
    banks = [attrs.pop(name) for name in BANKS]
    if any(w.dtype != torch.float32 or w.device.type != "cpu" or
           w.shape != (height, capacity) for w in banks):
        raise ValueError("Bank shape or precision changed")
    if capacity:
        pointers = {w.untyped_storage().data_ptr() for w in banks}
        if len(pointers) != len(banks):
            raise ValueError("Unexpected shared bank storage")
        _check_unshared(state, pointers)
    directory = _directory(path)
    directory.mkdir(exist_ok=True)
    stats = dict(dense_bytes=sum(w.nbytes for w in banks), new_bytes=0, reused=0)
    groups = []
    for start in range(0, capacity, width):
        groups.append([_store(directory,w[:,start:start+width].contiguous(),stats) for w in banks])
    state["bank_pages"] = dict(format=FORMAT, width=width, groups=groups,
                               hashes=[hashlib.sha256(w.numpy()).hexdigest() for w in banks])
    return dict(stats, groups=len(groups), linked_bytes=sum(
        (directory/d).stat().st_size for d in {d for group in groups for d in group}))


def unpack(path, state):
    from ziwago.cognition.language.readout import DendriticPlateauMatrixReadout
    meta = state["bank_pages"]
    width = DendriticPlateauMatrixReadout.output_capacity_block
    attrs = _attrs(state)
    height, capacity = _layout(attrs, width)
    def valid(group):
        return (isinstance(group,list) and len(group)==len(BANKS)
                and all(isinstance(d,str) and re.fullmatch("[0-9a-f]{64}",d) for d in group))
    if (not isinstance(meta,dict) or meta.get("format") != FORMAT
            or type(meta.get("width")) is not int or meta["width"] != width
            or not valid(meta.get("hashes")) or not isinstance(meta.get("groups"),list)
            or len(meta["groups"])*width != capacity or not all(map(valid,meta["groups"]))
            or any(k in attrs for k in BANKS)):
        raise ValueError("Incompatible bank page index")
    for col, (name, expected) in enumerate(zip(BANKS,meta["hashes"],strict=True)):
        w = torch.empty((height,capacity),dtype=torch.float32)
        for i, group in enumerate(meta["groups"]):
            raw = _read(_directory(path),group[col],height*width*4)
            w.numpy()[:,i*width:(i+1)*width] = np.frombuffer(raw,dtype=np.float32).reshape(height,width)
        if hashlib.sha256(w.numpy()).hexdigest() != expected:
            raise ValueError(f"Bank reconstruction failed for {name}")
        attrs[name] = w
    return state
