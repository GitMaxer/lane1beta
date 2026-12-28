"""Private W44/45 recorded projection / zonal eligibility CPU qualification.

Compiled binary32 ingredient only, no live hook, no native gain, winner,
recurrence, trace update, chemistry, telemetry or clock replacement.
Pinned C source is built only by explicitly calling this audit on Linux
x86-64. Actual native recorded frames and complete private owner state,
plus the raw projected/eligibility fields themselves, are checked.
"""
from contextlib import contextmanager
from copy import deepcopy
import ctypes
import hashlib
import inspect
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import tempfile
from time import perf_counter_ns
from types import FunctionType

import torch

from ziwago.cortex import moe_cortex as _native
from .recorded_projection import (_ZoneProjection, _cache_integrator, _native_equal,
                                  _same, _validate_owner)
from .native_factorized_dynamics import _source_guard, NATIVE_SOURCE_SHA256

KERNEL_SHA256="710680ad57b26e64598635c2a02d7a9036f6e35d274d3b77fa22d6e9f78dccf1"
ABI=4601
MODES=("full","torch_rows","c_dense","c_indexed","c_dense_eligibility","c_indexed_eligibility","native_projection_c_eligibility")
PROJECT=_native._project_zonal_events
ELIGIBILITY=_native._zonal_winner_eligibility
UNWRAPPED=inspect.unwrap(_native.CorticalSynapticMesh.integrate)
STAT_KEYS=("full_rows","partial_rows","reused_rows","projected_contacts",
           "routing_contacts","recomputed_columns","source_comparisons")


class KernelUnavailable(RuntimeError):
    pass


@contextmanager
def qualified_kernel():
    """Private, exact-source GCC build, no supplied executable or library."""
    if (platform.system()!="Linux" or platform.machine() not in ("x86_64","AMD64")
            or sys.byteorder!="little" or not Path("/usr/bin/gcc").is_file()):
        raise KernelUnavailable("qualified Linux x86-64 GCC unavailable")
    source=Path(__file__).with_suffix(".c").read_bytes()
    if hashlib.sha256(source).hexdigest()!=KERNEL_SHA256:
        raise ValueError("compiled recorded projection source mismatch")
    with tempfile.TemporaryDirectory(prefix="zano-private-compiled-record-") as work:
        root=Path(work)
        path=root/"kernel.c"; path.write_bytes(source)
        shared=root/"kernel.so"
        flags=("-std=c11","-O3","-shared","-fPIC","-msse2","-mfpmath=sse",
               "-ffp-contract=off","-fno-fast-math","-frounding-math",
               "-fexcess-precision=standard","-Wall","-Wextra","-Werror")
        env={"PATH":"/usr/bin:/bin","LC_ALL":"C"}
        start=perf_counter_ns()
        try:
            subprocess.run(("/usr/bin/gcc",*flags,str(path),"-o",str(shared),"-lm"),
                           check=True,capture_output=True,env=env,timeout=30)
        except (OSError,subprocess.SubprocessError) as exc:
            raise KernelUnavailable("private binary32 build failed") from exc
        compile_ns=perf_counter_ns()-start
        lib=ctypes.CDLL(str(shared))
        i64=ctypes.c_int64; integer=ctypes.c_int; ptr=ctypes.c_void_p
        lib.zano_recorded_abi.argtypes=[]; lib.zano_recorded_abi.restype=integer
        lib.zano_recorded_fp_ok.argtypes=[]; lib.zano_recorded_fp_ok.restype=integer
        lib.zano_recorded_index.argtypes=[i64]*3+[ptr]*4
        lib.zano_recorded_index.restype=integer
        lib.zano_recorded_project.argtypes=[i64]*3+[integer]*2+[ptr]*11
        lib.zano_recorded_project.restype=integer
        lib.zano_recorded_eligibility.argtypes=[i64]*3+[ptr]*5
        lib.zano_recorded_eligibility.restype=integer
        if lib.zano_recorded_abi()!=ABI:
            raise ValueError("private projection ABI mismatch")
        if not lib.zano_recorded_fp_ok():
            raise KernelUnavailable("unsupported SSE rounding/FTZ/DAZ")
        yield lib,compile_ns,flags


def _ptr(x):
    return x.data_ptr()


def _canonical(t,shape,dtype):
    return (type(t) is torch.Tensor and t.device.type=="cpu" and t.dtype==dtype
            and tuple(t.shape)==tuple(shape) and t.layout==torch.strided
            and t.is_contiguous() and not t.requires_grad
            and not t.is_neg() and not t.is_conj())


class _Compiled:
    def __init__(self,owner,lib,*,indexed,eligibility,native_projection=False):
        self.z,self.n,self.k=owner.n_zones,owner.n_population,owner.connections_per_source
        self.geo=(self.z,self.n,self.k)
        self.lib=lib; self.indexed=indexed; self.eligibility=eligibility; self.native_projection=native_projection
        self.graph=(owner.zone_targets,owner.zone_connection_weights)
        self.versions=tuple(t._version for t in self.graph)
        w=self.graph[1]
        # Admit +0 and ordinary finite nonnegative bounded weights only;
        # signed zero, unusual signed/out-of-range states take native path.
        self.supported=bool(((w.view(torch.int32)>=0)&(w<=1.)&torch.isfinite(w)).all())
        self.valid=False
        self.head=torch.empty(self.z,self.n,dtype=torch.long)
        self.next=torch.empty(self.z,self.n,self.k,dtype=torch.long)
        self.degree=torch.empty_like(self.head)
        self.previous=torch.empty(self.z,1,self.n)
        self.projected=torch.empty_like(self.previous)
        self.mark=torch.zeros(self.n,dtype=torch.uint8)
        self.dirty=torch.empty(self.n,dtype=torch.long)
        self.stat=(ctypes.c_int64*7)()
        self.last_projection=None
        self.last_eligibility=None
        self.counts={k:0 for k in STAT_KEYS}
        self.counts.update(compiled_projection_calls=0,compiled_eligibility_calls=0,
                           projection_fallback_calls=0,eligibility_fallback_calls=0,
                           projection_fallback_contacts=0)
        if self.supported and self.indexed:
            rc=lib.zano_recorded_index(*self.geo,_ptr(self.graph[0]),_ptr(self.head),
                                       _ptr(self.next),_ptr(self.degree))
            if rc:
                raise RuntimeError("private ordered index construction failed")

    def _graph(self,targets,weights):
        if (targets is not self.graph[0] or weights is not self.graph[1]
                or tuple(t._version for t in self.graph)!=self.versions):
            raise RuntimeError("private projection graph changed")

    def __call__(self,spikes,targets,weights,k,*,allow_sparse=False):
        self._graph(targets,weights)
        if k!=self.k:
            raise RuntimeError("projection fanout changed")
        if not self.native_projection and self.supported and _canonical(spikes,(self.z,1,self.n),torch.float32):
            rc=self.lib.zano_recorded_project(*self.geo,int(self.indexed),int(self.valid),
                _ptr(spikes),_ptr(targets),_ptr(weights),_ptr(self.head),_ptr(self.next),
                _ptr(self.degree),_ptr(self.previous),_ptr(self.projected),_ptr(self.mark),
                _ptr(self.dirty),ctypes.cast(self.stat,ctypes.c_void_p))
            if rc==0:
                self.valid=True
                self.counts["compiled_projection_calls"]+=1
                for key,value in zip(STAT_KEYS,self.stat):
                    self.counts[key]+=int(value)
                # Raw pointer writes are private, but notify Torch so storage
                # version semantics remain explicit if a later audit observes it.
                if self.stat[0] or self.stat[1]:
                    torch.autograd.graph.increment_version(self.projected)
                    torch.autograd.graph.increment_version(self.previous)
                self.last_projection=self.projected
                return self.projected
            if rc not in (1,2):
                raise RuntimeError("private compiled projection invariant")
        self.valid=False
        self.counts["projection_fallback_calls"]+=1
        self.counts["projection_fallback_contacts"]+=self.z*self.n*self.k
        self.last_projection=PROJECT(spikes,targets,weights,k,allow_sparse=allow_sparse)
        return self.last_projection

    def eligible(self,spikes,final_source,targets,weights):
        self._graph(targets,weights)
        if (self.eligibility and self.supported and
                _canonical(spikes,(self.z,1,self.n),torch.float32) and
                _canonical(final_source,(1,self.n),torch.long)):
            out=torch.empty_like(weights)
            rc=self.lib.zano_recorded_eligibility(*self.geo,_ptr(spikes),
                    _ptr(final_source),_ptr(targets),_ptr(weights),_ptr(out))
            if rc==0:
                torch.autograd.graph.increment_version(out)
                self.counts["compiled_eligibility_calls"]+=1
                self.last_eligibility=out
                return out
            if rc not in (1,2):
                raise RuntimeError("private compiled eligibility invariant")
        self.counts["eligibility_fallback_calls"]+=1
        self.last_eligibility=ELIGIBILITY(spikes,final_source,targets,weights)
        return self.last_eligibility


def _integrator(cache):
    # The reviewed native code is identical; only these two exact helper
    # references in the private function globals can differ. The second
    # is overridden only for the explicit eligibility ablation.
    if UNWRAPPED.__closure__ is not None:
        raise RuntimeError("native closure unsupported")
    g=dict(UNWRAPPED.__globals__)
    g["_project_zonal_events"]=cache
    if cache.eligibility:
        g["_zonal_winner_eligibility"]=cache.eligible
    fn=FunctionType(UNWRAPPED.__code__,g,UNWRAPPED.__name__,UNWRAPPED.__defaults__,None)
    fn.__kwdefaults__=UNWRAPPED.__kwdefaults__
    return fn


def _endpoint(segment,mode,lib):
    # Include owner clone and mode preparation, plus every native/candidate
    # physical tick; compare full raw/frame/owner outside measured spans.
    start=perf_counter_ns()
    owner=deepcopy(segment.start)
    if mode=="full":
        cache=None
        run=lambda o,**kw:o.integrate(**kw)
    elif mode=="torch_rows":
        cache=_ZoneProjection(owner)
        run=_cache_integrator(cache)
    else:
        cache=_Compiled(owner,lib,indexed=mode in ("c_indexed","c_indexed_eligibility"),
                        eligibility=mode.endswith("eligibility"),
                        native_projection=mode=="native_projection_c_eligibility")
        run=_integrator(cache)
    prepare_ns=perf_counter_ns()-start
    compute_ns=0
    raw_checks=0; raw_eligibility_checks=0
    for call in segment.calls:
        kw=call.kwargs
        start=perf_counter_ns()
        frame=run(owner,**kw)
        compute_ns+=perf_counter_ns()-start
        if not _same(frame,call.frame):
            raise AssertionError(f"{mode}: full native recorded frame changed")
        _native_equal(owner,call.after)
        if cache is not None:
            spikes=kw["spikes_by_zone"].detach().float()
            raw=PROJECT(spikes,owner.zone_targets,owner.zone_connection_weights,
                        owner.connections_per_source,allow_sparse=kw["sparse_projection"])
            actual=cache.projected if mode=="torch_rows" else cache.last_projection
            if not _same(raw,actual):
                raise AssertionError(f"{mode}: raw projection changed")
            raw_checks+=1
            if mode.endswith("eligibility"):
                raw_e=ELIGIBILITY(spikes,frame.final_source,owner.zone_targets,owner.zone_connection_weights)
                if not _same(raw_e,cache.last_eligibility):
                    raise AssertionError("raw zonal eligibility changed")
                raw_eligibility_checks+=1
    stats={} if cache is None else (
        {"projected_rows":cache.rows,"native_rows":cache.full_rows} if mode=="torch_rows" else cache.counts)
    return {"prepare_ns":prepare_ns,"compute_ns":compute_ns,"endpoint_ns":prepare_ns+compute_ns,
            "raw_projection_checks":raw_checks,"raw_eligibility_checks":raw_eligibility_checks,
            "ticks":len(segment.calls),"counts":stats,
            "workspace_bytes":sum(t.numel()*t.element_size() for t in (
                cache.head,cache.next,cache.degree,cache.previous,cache.projected,cache.mark,cache.dirty))
                if isinstance(cache,_Compiled) else 0}


@torch.no_grad()
def qualify_compiled(segments,*,repeats=3):
    """Compare independent native/recorded/candidate raw and full endpoints."""
    _source_guard()
    if type(repeats) is not int or not 1<=repeats<=5:
        raise ValueError("bounded endpoint repetitions")
    if type(segments) not in (tuple,list) or not segments:
        raise ValueError("bounded recorded segments")
    if sum(len(s.calls) for s in segments)>256 or any(not s.calls for s in segments):
        raise ValueError("bounded recorded ticks")
    rows=[]
    with qualified_kernel() as (lib,compile_ns,flags):
        for i,segment in enumerate(segments):
            _validate_owner(segment.start)
            endpoints={m:[] for m in MODES}
            for repeat in range(repeats):
                k=(i+repeat)%len(MODES)
                for mode in MODES[k:]+MODES[:k]:
                    endpoints[mode].append(_endpoint(segment,mode,lib))
            rows.append({"segment":i,"geometry":[segment.start.n_zones,segment.start.n_population,
                         segment.start.connections_per_source],"ticks":len(segment.calls),
                         "telemetry":segment.start.collect_telemetry,"endpoints":endpoints})
    aggregate={m:sum(statistics.median(e["endpoint_ns"] for e in row["endpoints"][m])
                     for row in rows) for m in MODES}
    return {"scope":"detached actual recorded native Mesh; not live speed",
            "source":NATIVE_SOURCE_SHA256,"kernel":KERNEL_SHA256,"compile_ns":compile_ns,
            "compiler_flags":flags,"repeats":repeats,"unique_frames":sum(r["ticks"] for r in rows),
            "endpoint_comparisons":sum(len(r["endpoints"]["full"]) for r in rows),
            "aggregate_median_endpoint_ns":aggregate,
            "all_raw_fields_frames_and_owners_exact":True,"rows":rows}
