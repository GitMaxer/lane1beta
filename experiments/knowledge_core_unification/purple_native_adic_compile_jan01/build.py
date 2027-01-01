"""Explicit portable source build for research only; output outside repository."""
import argparse,subprocess,json
from pathlib import Path
from time import perf_counter_ns
from hashlib import sha256
def build(output,cc):
    source=Path(__file__).with_name('adic_compile.c');dest=Path(output).resolve();assert dest.parent.is_dir();assert dest.suffix=='.so'
    cmd=[cc,'-std=c99','-O3','-Wall','-Wextra','-Werror','-fPIC','-shared',str(source),'-o',str(dest)]
    t=perf_counter_ns();subprocess.run(cmd,check=True);ns=perf_counter_ns()-t
    version=subprocess.run([cc,'--version'],check=True,capture_output=True,text=True).stdout.splitlines()[0]
    return dict(compiler=version,flags=cmd[1:8],compile_ns=ns,source_sha256=sha256(source.read_bytes()).hexdigest(),library_bytes=dest.stat().st_size,library_sha256=sha256(dest.read_bytes()).hexdigest())
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('output');p.add_argument('--cc',default='cc');a=p.parse_args();print(json.dumps(build(a.output,a.cc),indent=2))
