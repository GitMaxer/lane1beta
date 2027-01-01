"""Reassemble only nine public raw compressed Git objects, in caller-chosen directory."""
import argparse,hashlib,subprocess
from pathlib import Path
from audit import DATA,hash_file
PINS={'4051-256':'262dd6cfff6a407dac39e492a3a7b93d06b9752e','4057-256':'262dd6cfff6a407dac39e492a3a7b93d06b9752e','4057-512':'dd03d0d13e5c8843e6792878feb436d7385e9373'}
def fetch(repo,out):
    for k,(folder,_) in DATA.items():
        pin=PINS[k];prefix='ask-to-test/'+folder+'/'
        d=out/folder;d.mkdir(parents=True,exist_ok=True)
        files=subprocess.check_output(['git','-C',str(repo),'ls-tree','-r','--name-only',pin,prefix],text=True).splitlines()
        manifest=next(f for f in files if Path(f).name.startswith('RAW-PARTS'))
        def read(name):return subprocess.check_output(['git','-C',str(repo),'show',pin+':'+name])
        b=read(manifest);(d/Path(manifest).name).write_bytes(b)
        for z in b.decode().splitlines():
            h,n=z.split();p=d/n
            if p.parent!=d:raise ValueError('unsafe part name')
            with p.open('wb') as f:subprocess.run(['git','-C',str(repo),'show',pin+':'+prefix+n],stdout=f,check=True)
            if hash_file(p)!=h:raise ValueError('part hash mismatch')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('repo',type=Path);p.add_argument('archive',type=Path);a=p.parse_args();fetch(a.repo,a.archive)
