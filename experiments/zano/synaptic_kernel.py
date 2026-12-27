"""Private, source-pinned C kernel builder. No supplied executable/library path."""
from ctypes import CDLL, c_int, c_int64, c_float, c_void_p
from functools import lru_cache
import hashlib
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
from time import perf_counter_ns

SOURCE_SHA256="2d2d77db926e5b282887334106ead18288fc5e09750a015d332a238db506520f"
FLAGS=("-std=c11","-O3","-shared","-fPIC","-Wall","-Wextra","-Werror",
       "-fno-fast-math","-ffp-contract=off","-frounding-math",
       "-fexcess-precision=standard","-march=x86-64","-mfpmath=sse")


class KernelUnavailable(RuntimeError):
    pass


@lru_cache(maxsize=1)
def _build(source_bytes):
    if sys.platform!="linux" or platform.machine() not in ("x86_64","AMD64") or sys.byteorder!="little":
        raise KernelUnavailable("requires Linux x86-64 little endian")
    cc=shutil.which("gcc")
    if cc is None:
        raise KernelUnavailable("GCC unavailable")
    tmp=tempfile.TemporaryDirectory(prefix="zano-wave44-")
    p=Path(tmp.name)
    source=p/"kernel.c"
    source.write_bytes(source_bytes)
    library=p/"kernel.so"
    begin=perf_counter_ns()
    try:
        subprocess.run([cc,*FLAGS,str(source),"-o",str(library),"-lm"],
                       check=True,capture_output=True,timeout=60)
        lib=CDLL(str(library))
    except (OSError,subprocess.SubprocessError) as exc:
        tmp.cleanup()
        raise KernelUnavailable("Wave44 compilation/load failed") from exc
    for name,args in (
        ("zano_abi",[]),("zano_fp_ok",[]),
        ("zano_index",[c_int64]*2+[c_void_p]*4),
        ("zano_move",[c_int64]*5+[c_void_p]*3),
        ("zano_project",[c_int64]*2+[c_int]*2+[c_void_p]*11),
        ("zano_fuse",[c_int64]*3+[c_float]+[c_void_p]*13),
        ("zano_tick",[c_int64]*3+[c_int]*2+[c_float]+[c_void_p]*20),
    ):
        f=getattr(lib,name)
        f.argtypes=args
        f.restype=c_int
    if lib.zano_abi()!=4401:
        tmp.cleanup()
        raise RuntimeError("Wave44 compiled ABI mismatch")
    # Keep directory/lifetime private for the complete process.
    return lib,tmp,perf_counter_ns()-begin


def kernel():
    source=Path(__file__).with_name("synaptic_kernel.c").read_bytes()
    if hashlib.sha256(source).hexdigest()!=SOURCE_SHA256:
        raise RuntimeError("Wave44 C source not qualified")
    lib,_,elapsed=_build(source)
    if lib.zano_fp_ok()!=1:
        raise KernelUnavailable("noncanonical floating point environment")
    return lib,elapsed
