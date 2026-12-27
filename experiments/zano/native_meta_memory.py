"""Conservative CPU runtime compatibility fingerprint for measured costs."""
import hashlib
import inspect
import json
import os
from pathlib import Path
import platform
import sys
import torch
import native_dual_time
import native_arbitration
import neuroenergetic_arbitration
import neuroenergetic_meta_memory
import metabolic_scheduler
import dual_time
from ziwago.cortex.moe_cortex import CorticalSynapticMesh
from neuroenergetic_meta_memory import Domain

def _hash(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":")).encode()).hexdigest()

def current_domain():
    modules=(native_dual_time,native_arbitration,neuroenergetic_arbitration,
             neuroenergetic_meta_memory,metabolic_scheduler,dual_time,sys.modules[__name__])
    paths=[Path(inspect.getfile(m)) for m in modules]+[Path(inspect.getfile(CorticalSynapticMesh))]
    implementation=_hash([(p.name,hashlib.sha256(p.read_bytes()).hexdigest()) for p in paths])
    cpuinfo={}
    if Path("/proc/cpuinfo").is_file():
        for line in Path("/proc/cpuinfo").read_text(errors="replace").splitlines():
            if not line.strip() and cpuinfo:break
            if ":" in line:
                k,v=line.split(":",1)
                if k.strip() in ("model name","vendor_id","cpu family","model","stepping","flags"):
                    cpuinfo[k.strip()]=v.strip()
    hardware=_hash(dict(system=platform.system(),machine=platform.machine(),
                        processor=platform.processor(),cpuinfo=cpuinfo,
                        capability=torch.backends.cpu.get_cpu_capability()))
    runtime=_hash(dict(python=sys.version,torch=str(torch.__version__),dtype=str(torch.get_default_dtype()),
                       deterministic=torch.are_deterministic_algorithms_enabled(),platform=platform.release()))
    affinity=len(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else os.cpu_count()
    threads=_hash(dict(torch=torch.get_num_threads(),interop=torch.get_num_interop_threads(),affinity=affinity,
                       omp=os.environ.get("OMP_NUM_THREADS"),mkl=os.environ.get("MKL_NUM_THREADS")))
    return Domain(implementation,runtime,hardware,threads,"cpu-b1-held-exact-epoch-endpoint-ns-per-tick-v1")

def graph_digest(owner):
    """Provenance only; not a compatibility key for cross-wiring cost priors."""
    h=hashlib.sha256()
    for name in ("zone_targets","zone_connection_weights","recurrent_targets","recurrent_connection_weights"):
        t=getattr(owner,name).detach().cpu().contiguous()
        h.update(name.encode());h.update(str(t.dtype).encode());h.update(str(tuple(t.shape)).encode())
        h.update(t.numpy().tobytes())
    return h.hexdigest()
