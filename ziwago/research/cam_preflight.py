"""Read-only static checkpoint/host preflight, not G3 A–G or native acceptance.

Use official weights_only FakeTensorMode to inspect tensor metadata on the
verified open file handle. No tensor weight storage or model construction.
"""
from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path,PurePosixPath
import re
import shutil
import stat
import struct
import subprocess
import zipfile

_MAX_FILE=80*(1<<30)
_MAX_METADATA=32*(1<<20)
_MAX_MEMBERS=100_000
_MAX_NODES=2_000_000
_MAX_DEPTH=96
_REQUIRED=("schema_version","tokenizer_sha256","col_to_tok","tok_to_col","w_dend_out",
           "pos_phase_vecs","w_basal_branch","w_apical_branch","vsa_encoder_state",
           "moe_cortex_state","son_motor_state","chemistry_state")
_SCHEMA="ziwago.checkpoint.v16.2"
_HASH=re.compile(r"^[0-9a-f]{64}$")


def _pin(value,label,optional=False):
    if value is None and optional:return
    if type(value) is not str or _HASH.fullmatch(value) is None:
        raise ValueError(f"{label} must be a lowercase exact SHA256")


def _positive_num(value,label,lo,hi):
    if type(value) not in (int,float) or not math.isfinite(value) or not lo<=value<=hi:
        raise ValueError(f"Invalid {label}")


def _file_identity(st):
    return st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns


def _sha_stream(stream):
    h=hashlib.sha256();count=0
    while True:
        chunk=stream.read(1<<20)
        if not chunk:break
        count+=len(chunk)
        if count>_MAX_FILE:raise ValueError("Checkpoint exceeds bounded file size")
        h.update(chunk)
    return h.hexdigest(),count


def _zip_storage_layout(stream):
    stream.seek(0)
    with zipfile.ZipFile(stream) as archive:
        members=archive.infolist()
        if not 1<=len(members)<=_MAX_MEMBERS:raise ValueError("ZIP member count outside bounded format")
        names=[z.filename for z in members]
        if len(set(names))!=len(names):raise ValueError("Duplicate ZIP member")
        for z in members:
            p=PurePosixPath(z.filename)
            if (not z.filename or p.is_absolute() or "\\" in z.filename
                or any(x in (".","..") for x in z.filename.split("/"))
                or z.flag_bits&1 or z.compress_type!=zipfile.ZIP_STORED
                or z.file_size<0 or z.compress_size!=z.file_size):
                raise ValueError("Unsupported native ZIP member or storage compression")
        metadata=[n for n in names if n.endswith("/data.pkl")]
        if len(metadata)!=1:raise ValueError("Require one native torch ZIP data.pkl")
        prefix=metadata[0][:-len("data.pkl")]
        if not prefix or any(not n.startswith(prefix) for n in names):raise ValueError("Inconsistent torch ZIP root")
        storage={};non_storage_bytes=0
        for z in members:
            sub=z.filename[len(prefix):]
            if sub.startswith("data/"):
                token=sub[5:]
                if not token.isdigit() or "/" in token:raise ValueError("Invalid torch storage member identity")
                stream.seek(z.header_offset);header=stream.read(30)
                if len(header)!=30 or header[:4]!=b"PK\x03\x04":raise ValueError("Malformed storage local header")
                name_len,extra_len=struct.unpack_from("<HH",header,26)
                offset=z.header_offset+30+name_len+extra_len
                if offset in storage or offset+z.file_size>archive.start_dir:
                    raise ValueError("Duplicate or out-of-bounds storage extent")
                storage[offset]=z.file_size
            else:
                non_storage_bytes+=z.file_size
                if non_storage_bytes>_MAX_METADATA:raise ValueError("Checkpoint metadata exceeds bounded inspection size")
        if not storage:raise ValueError("No serialized tensor storages")
        end=-1
        for offset,size in sorted(storage.items()):
            if offset<end:raise ValueError("Overlapping serialized storage members")
            end=offset+size
        if sum(storage.values())>_MAX_FILE:raise ValueError("Serialized storage size outside bounded format")
        return storage,dict(member_count=len(members),metadata_bytes=non_storage_bytes,zip_storage_count=len(storage),
                            zip_storage_bytes=sum(storage.values()))


def _walk_fake(payload,storage):
    import torch
    from torch._subclasses.fake_tensor import FakeTensor
    rows=[];referenced={};active=set();nodes=0
    def visit(obj,parts,depth):
        nonlocal nodes
        nodes+=1
        if nodes>_MAX_NODES or depth>_MAX_DEPTH:raise ValueError("Checkpoint object graph exceeds bounded metadata inspection")
        if isinstance(obj,torch.Tensor):
            if not isinstance(obj,FakeTensor) or obj.layout!=torch.strided:raise ValueError("Only official fake strided metadata accepted")
            handle=obj.untyped_storage()
            offset=getattr(handle,"_checkpoint_offset",None);size=int(handle.nbytes())
            if type(offset) is not int or offset not in storage or storage[offset]!=size:
                raise ValueError("Fake storage extent disagrees with torch ZIP")
            shape=tuple(int(x) for x in obj.shape);stride=tuple(int(x) for x in obj.stride())
            start=int(obj.storage_offset());item=int(obj.element_size())
            if len(shape)>32 or len(shape)!=len(stride) or start<0 or item<1 or any(x<0 for x in (*shape,*stride)):
                raise ValueError("Invalid tensor geometry")
            if obj.numel() and (start+sum((x-1)*y for x,y in zip(shape,stride))+1)*item>size:
                raise ValueError("Fake tensor view exceeds storage")
            referenced[offset]=size
            rows.append((parts,offset,shape,str(obj.dtype)))
            return
        if isinstance(obj,(dict,list,tuple,set,frozenset)):
            key=id(obj)
            if key in active:raise ValueError("Recursive checkpoint metadata")
            active.add(key)
            try:
                iterator=obj.items() if isinstance(obj,dict) else enumerate(obj)
                for k,v in iterator:
                    if type(k) not in (str,int) and not (type(k) is tuple and len(k)<=32 and all(type(x) in (str,int) for x in k)):
                        raise ValueError("Unsupported metadata map key")
                    visit(v,(*parts,str(k)),depth+1)
            finally:active.remove(key)
            return
        if obj is None or type(obj) in (str,int,float,bool,bytes) or isinstance(obj,(torch.dtype,torch.device)):
            return
        raise ValueError("Unsupported checkpoint metadata object")
    visit(payload,(),0)
    if referenced!=storage:raise ValueError("Unreferenced or missing serialized storage")
    return rows,referenced


def _static_schema(payload,expected_schema,expected_tokenizer):
    import torch
    if not isinstance(payload,dict) or any(k not in payload for k in _REQUIRED):
        raise ValueError("Missing canonical native checkpoint metadata keys")
    schema=payload["schema_version"];tok=payload["tokenizer_sha256"]
    if schema!=expected_schema or type(tok) is not str or _HASH.fullmatch(tok) is None:
        raise ValueError("Checkpoint static schema or tokenizer identity differs")
    if expected_tokenizer is not None and tok!=expected_tokenizer:raise ValueError("Checkpoint tokenizer pin differs")
    vocab=payload["col_to_tok"];reverse=payload["tok_to_col"]
    if type(vocab) is not list or type(reverse) is not dict or not vocab or len(vocab)!=len(reverse):
        raise ValueError("Invalid native vocabulary metadata")
    if any(type(t) is not int or reverse.get(t,reverse.get(str(t)))!=i for i,t in enumerate(vocab)):
        raise ValueError("Native vocabulary metadata not bijective")
    w=payload["w_dend_out"];bas=payload["w_basal_branch"];api=payload["w_apical_branch"]
    if (not all(isinstance(t,torch.Tensor) for t in (w,bas,api,payload["pos_phase_vecs"]))
        or w.ndim!=2 or w.shape[1]!=len(vocab) or bas.ndim!=2 or api.ndim!=2
        or bas.shape[1]!=w.shape[0] or api.shape[1]!=w.shape[0]):
        raise ValueError("Static native projector topology mismatch")
    vsa=payload["vsa_encoder_state"]
    if not isinstance(vsa,dict) or any(not isinstance(vsa.get(k),torch.Tensor) for k in ("micro_weights","base_active_bins","w_proj")):
        raise ValueError("Missing static VSA tensor metadata")
    runtime=payload.get("core_runtime_state")
    if isinstance(runtime,dict):
        core=runtime.get("core");rd=core.get("dendritic_plateau_readout") if isinstance(core,dict) else None
        attrs=rd.get("attributes") if isinstance(rd,dict) else None
        if not isinstance(attrs,dict):raise ValueError("Missing authoritative runtime readout metadata")
        rt_vocab=attrs.get("col_to_tok");rt_reverse=attrs.get("tok_to_col");rt_w=attrs.get("w_dend_out")
        if (rt_vocab!=vocab or not isinstance(rt_reverse,dict) or len(rt_reverse)!=len(vocab)
            or any(rt_reverse.get(t)!=i for i,t in enumerate(vocab)) or not isinstance(rt_w,torch.Tensor)
            or rt_w.ndim!=2 or rt_w.shape[0]!=w.shape[0] or rt_w.shape[1]<len(vocab)):
            raise ValueError("Authoritative runtime readout metadata disagrees")
    return dict(schema_version=schema,tokenizer_sha256=tok,vocabulary_columns=len(vocab),readout_shape=list(w.shape),
                authoritative_runtime=isinstance(runtime,dict),full_native_validation=False)


def _host_limits(ram_pct,ram_free_pct,planned_device,gpu_index):
    import psutil
    vm=psutil.virtual_memory();total=int(vm.total);available=int(vm.available)
    # cgroup v2 may be more restrictive than host-reported totals.
    try:
        cap_text=Path("/sys/fs/cgroup/memory.max").read_text().strip()
        if cap_text!="max":
            cap=int(cap_text);used=int(Path("/sys/fs/cgroup/memory.current").read_text().strip())
            total=min(total,cap);available=min(available,max(0,cap-used))
    except (OSError,ValueError):pass
    ram_cap=int(min(total*ram_pct/100,available*ram_free_pct/100))
    result=dict(actual_ram_total_bytes=total,actual_ram_available_bytes=available,planned_ram_cap_bytes=ram_cap,
        ram_pct=ram_pct,ram_free_pct=ram_free_pct,planned_device=planned_device,gpu=None)
    if planned_device=="cuda":
        utility=shutil.which("nvidia-smi")
        if utility:
            try:
                line=subprocess.check_output([utility,"--id="+str(gpu_index),"--query-gpu=memory.total,memory.free",
                    "--format=csv,noheader,nounits"],text=True,timeout=10).strip()
                tot,free=(int(x.strip())*(1<<20) for x in line.split(","))
                result["gpu"]=dict(index=gpu_index,total_bytes=tot,free_bytes=free,planned_cap_bytes=int(min(tot,free)*.85))
            except (OSError,ValueError,subprocess.SubprocessError):pass
    return result


def preflight_checkpoint(path,*,expected_sha256,expected_tokenizer_sha256=None,expected_source_sha256=None,
                         expected_schema=_SCHEMA,planned_device="cpu",ram_pct=45.,ram_free_pct=55.,gpu_index=0):
    """Static-only fail-closed admission. Never authorizes native load/training."""
    _pin(expected_sha256,"Checkpoint");_pin(expected_tokenizer_sha256,"Tokenizer",True);_pin(expected_source_sha256,"Runtime source",True)
    _positive_num(ram_pct,"RAM percentage",5,95);_positive_num(ram_free_pct,"free RAM percentage",5,100)
    if planned_device not in ("cpu","cuda") or type(gpu_index) is not int or not 0<=gpu_index<=64 or type(expected_schema) is not str:
        raise ValueError("Invalid preflight configuration")
    from ziwago.organism.trainer_handoff import runtime_source_sha256
    source=runtime_source_sha256();host=_host_limits(ram_pct,ram_free_pct,planned_device,gpu_index)
    blockers=[];report=dict(schema="cam.static-g3-preflight.v1",status="BLOCKED",blockers=blockers,
        checkpoint=str(Path(path)),expected_checkpoint_sha256=expected_sha256,actual_source_sha256=source,
        host=host,metadata=None,checkpoint_sha256=None,model_constructed=False,tensor_data_materialized=False,
        G3_tested=False,release_permitted=False,full_native_validation=False)
    if expected_source_sha256 is None:blockers.append("SOURCE_PIN_REQUIRED")
    elif expected_source_sha256!=source:blockers.append("SOURCE_PIN_MISMATCH")
    if expected_tokenizer_sha256 is None:blockers.append("TOKENIZER_PIN_REQUIRED")
    if planned_device=="cuda" and host["gpu"] is None:blockers.append("NO_MEASURED_CUDA_DEVICE")
    try:
        with Path(path).open("rb") as stream:
            before=os.fstat(stream.fileno())
            if not stat.S_ISREG(before.st_mode) or not 1<=before.st_size<=_MAX_FILE:
                blockers.append("UNSUPPORTED_CHECKPOINT_FILE");return report
            if _file_identity(Path(path).stat())!=_file_identity(before):
                blockers.append("CHECKPOINT_IDENTITY_CHANGED");return report
            actual,scanned=_sha_stream(stream);report.update(checkpoint_sha256=actual,hashed_bytes=scanned)
            if actual!=expected_sha256:
                blockers.append("CHECKPOINT_SHA_MISMATCH");return report
            storage,layout=_zip_storage_layout(stream)
            import torch
            from torch._subclasses.fake_tensor import FakeTensorMode
            stream.seek(0)
            with FakeTensorMode():
                payload=torch.load(stream,weights_only=True,map_location="cpu")
            rows,referenced=_walk_fake(payload,storage)
            layout.update(tensor_metadata_count=len(rows),unique_fake_storage_count=len(referenced),
                          unique_fake_storage_bytes=sum(referenced.values()))
            static=_static_schema(payload,expected_schema,expected_tokenizer_sha256)
            runtime_offsets={off for parts,off,_,_ in rows if parts and parts[0]=="core_runtime_state"}
            layout["authoritative_runtime_unique_storage_bytes"]=sum(referenced[off] for off in runtime_offsets)
            report["metadata"]={**layout,**static}
            if _file_identity(os.fstat(stream.fileno()))!=_file_identity(before) or _file_identity(Path(path).stat())!=_file_identity(before):
                blockers.append("CHECKPOINT_IDENTITY_CHANGED");return report
            dense=sum(storage.values())
            # Conservative planning screen, NOT measured restoration peak.
            headroom=max(128*(1<<20),int(dense*.25));planning=dense+headroom
            report["resource_screen"]=dict(dense_serialized_storage_bytes=dense,heuristic_headroom_bytes=headroom,
                conservative_planning_bytes=planning,measured_restore_peak=False)
            if planning>host["planned_ram_cap_bytes"]:blockers.append("STATIC_RAM_SCREEN_EXCEEDS_CAP")
            if planned_device=="cuda" and host["gpu"] is not None and planning>host["gpu"]["planned_cap_bytes"]:
                blockers.append("STATIC_VRAM_SCREEN_EXCEEDS_CAP")
    except FileNotFoundError:blockers.append("CHECKPOINT_NOT_AVAILABLE")
    except (OSError,ValueError,RuntimeError,zipfile.BadZipFile,EOFError) as exc:
        blockers.append("STATIC_METADATA_REJECTED:"+type(exc).__name__)
        report["metadata_rejection_detail"]=str(exc)[:240]
    except Exception as exc:
        # Official weights-only loader can raise UnpicklingError or version
        # dependent format errors. Never retry with unsafe loader/allowlist.
        blockers.append("STATIC_METADATA_REJECTED:"+type(exc).__name__)
    if not blockers:report["status"]="STATIC_READY_FOR_EXACT_NATIVE_PREFLIGHT"
    return report
