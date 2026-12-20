"""Local multi-process driver. Windows children inherit the same Job Object."""
import argparse
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
import mesh_voice


def main():
    if os.name=="nt":
        mesh_voice.verify_limiter()
    cli=argparse.ArgumentParser()
    cli.add_argument("--workers",type=int,required=True)
    cli.add_argument("--timeout",type=int,default=300)
    cli.add_argument("action",choices=("capture","fit"))
    cli.add_argument("options",nargs=argparse.REMAINDER)
    a=cli.parse_args()
    if a.workers<1 or a.timeout<=0 or any(opt in ("--world","--rank") for opt in a.options):
        cli.error("Use positive limits and let workers assign lane ownership")
    procs=[]
    deadline=time.monotonic()+a.timeout
    try:
        if a.action=="fit":
            with socket.socket() as sock:
                sock.bind(("127.0.0.1",0))
                port=sock.getsockname()[1]
        for i in range(a.workers):
            env={**os.environ,"OMP_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1","MKL_NUM_THREADS":"1"}
            command=[sys.executable,"-I","-B",str(Path(__file__).with_name("scalable_learning.py")),
                     a.action,*a.options]
            if a.action=="capture":
                command.extend(["--rank",str(i),"--world",str(a.workers)])
            else:
                env.update(RANK=str(i),LOCAL_RANK=str(i),WORLD_SIZE=str(a.workers),
                           MASTER_ADDR="127.0.0.1",MASTER_PORT=str(port))
                if os.name=="nt":
                    env["USE_LIBUV"]="0"
            procs.append(subprocess.Popen(command,env=env))
        while any(p.poll() is None for p in procs):
            if any(p.poll() not in (0,None) for p in procs):
                raise RuntimeError("Worker failed")
            if time.monotonic()>=deadline:
                raise TimeoutError("Worker group deadline")
            time.sleep(.25)
        if any(p.returncode for p in procs):
            raise RuntimeError("Worker failed")
    finally:
        for p in procs:
            if p.poll() is None:
                p.kill()
            p.wait()


if __name__=="__main__":
    main()
