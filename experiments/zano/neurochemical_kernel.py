"""Wave45 private C build; both the Wave44 and Wave45 source bytes pinned."""
from ctypes import CDLL,c_int,c_int64,c_float,c_void_p
from functools import lru_cache
import hashlib
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
from time import perf_counter_ns
from synaptic_kernel import FLAGS,KernelUnavailable,SOURCE_SHA256 as W44_SHA256

SOURCE_SHA256="69fb1e30faafa41c80e94f1b5a5f9afaf9f90441629fb421d763695ba9e62faf"


@lru_cache(maxsize=1)
def _build(base,source):
    if sys.platform!="linux" or platform.machine() not in ("x86_64","AMD64") or sys.byteorder!="little":
        raise KernelUnavailable("requires Linux x86-64 little endian")
    cc=shutil.which("gcc")
    if cc is None:
        raise KernelUnavailable("GCC unavailable")
    tmp=tempfile.TemporaryDirectory(prefix="zano-wave45-")
    p=Path(tmp.name)
    (p/"synaptic_kernel.c").write_bytes(base)
    (p/"neurochemical_kernel.c").write_bytes(source)
    libpath=p/"kernel.so"
    begin=perf_counter_ns()
    try:
        subprocess.run([cc,*FLAGS,str(p/"neurochemical_kernel.c"),"-o",str(libpath),"-lm"],
                       check=True,capture_output=True,timeout=60)
        lib=CDLL(str(libpath))
    except (OSError,subprocess.SubprocessError) as exc:
        tmp.cleanup()
        raise KernelUnavailable("Wave45 compilation/load failed") from exc
    for name,args in (
        ("zano_abi",[]),("zano_fp_ok",[]),("zano_field_abi",[]),
        ("zano_index",[c_int64]*2+[c_void_p]*4),
        ("zano_move",[c_int64]*5+[c_void_p]*3),
        ("zano_project",[c_int64]*2+[c_int]*2+[c_void_p]*11),
        ("zano_tick",[c_int64]*3+[c_int]*2+[c_float]+[c_void_p]*20),
        ("zano_tick_direct",[c_int64]*3+[c_int]*2+[c_float]+[c_void_p]*20),
        ("zano_fuse_direct",[c_int64]*3+[c_float]+[c_void_p]*13),
        ("zano_gain_probe",[c_int64,c_int,c_void_p,c_void_p]),
        ("zano_zonal_index",[c_int64]*3+[c_void_p]*4),
        ("zano_field_prepare",[c_int64]*3+[c_int]*4+[c_float]*2+[c_void_p]*23),
    ):
        f=getattr(lib,name);f.argtypes=args;f.restype=c_int
    lib.zano_changed_rows.argtypes=[c_int64,c_int64,c_int,c_void_p,c_void_p]
    lib.zano_changed_rows.restype=c_int64
    if lib.zano_abi()!=4401 or lib.zano_field_abi()!=4501:
        tmp.cleanup()
        raise RuntimeError("Wave45 compiled ABI mismatch")
    return lib,tmp,perf_counter_ns()-begin


def kernel():
    p=Path(__file__)
    base=p.with_name("synaptic_kernel.c").read_bytes()
    source=p.with_name("neurochemical_kernel.c").read_bytes()
    if hashlib.sha256(base).hexdigest()!=W44_SHA256 or hashlib.sha256(source).hexdigest()!=SOURCE_SHA256:
        raise RuntimeError("Wave45 C source not qualified")
    lib,_,elapsed=_build(base,source)
    if lib.zano_fp_ok()!=1:
        raise KernelUnavailable("noncanonical floating point environment")
    return lib,elapsed
