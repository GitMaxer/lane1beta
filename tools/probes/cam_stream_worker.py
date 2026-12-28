"""Fresh lightweight codec worker, deliberately no Torch model import."""
import argparse,hashlib,json,resource,time
from pathlib import Path
from ziwago.research.cam_checkpoint_stream import create_stream_delta,reconstruct_stream_delta
from ziwago.research.cam_checkpoint_trajectory import create_delta_file,reconstruct_delta_file

def sha_file(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        while b:=f.read(1<<20):h.update(b)
    return h.hexdigest()

def proc_memory():
    # Linux process-local high-water mark, not parent process' prior high
    # water potentially inherited by ru_maxrss after fork/exec.
    vals={}
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith(("VmRSS:","VmHWM:")):
                k,v,*_=line.split();vals[k.rstrip(":")]=int(v)*1024
    if set(vals)!={"VmRSS","VmHWM"}:raise RuntimeError("Linux process memory receipt unavailable")
    return vals

def worker(mode,b,t,d,r):
    before=proc_memory();start=time.perf_counter()
    if mode in ("stream","neighbor"):
        s=create_stream_delta(b,t,d,chunk_size=1<<20,adjacent_refs=(mode=="neighbor"));enc=time.perf_counter()-start;start=time.perf_counter()
        v=reconstruct_stream_delta(b,d,r,trusted_base_sha256=s["base_sha256"],trusted_target_sha256=s["target_sha256"],trusted_delta_sha256=s["archive_sha256"])
    else:
        s=create_delta_file(b,t,d);enc=time.perf_counter()-start;start=time.perf_counter()
        v=reconstruct_delta_file(b,d,r,trusted_base_sha256=s["base_sha256"],trusted_target_sha256=s["target_sha256"],trusted_delta_sha256=s["archive_sha256"])
    dec=time.perf_counter()-start
    assert sha_file(r)==sha_file(t)==s["target_sha256"]
    after=proc_memory()
    return dict(mode=mode,codec=s,restore=v,encode_seconds=enc,decode_seconds=dec,
        measurement="fresh_lightweight_linux_ProcVmHWM",process_current_rss_before_bytes=before["VmRSS"],process_peak_rss_before_bytes=before["VmHWM"],
        process_current_rss_after_bytes=after["VmRSS"],process_peak_rss_bytes=after["VmHWM"],
        inherited_resource_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--mode",choices=("stream","neighbor","bounded"),required=True);p.add_argument("--files",nargs=4,type=Path,required=True);a=p.parse_args()
    print(json.dumps(worker(a.mode,*a.files)))
if __name__=="__main__":main()
