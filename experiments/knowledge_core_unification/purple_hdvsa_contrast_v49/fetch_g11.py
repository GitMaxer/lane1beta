"""Reassemble immutable Git evidence locally; no network contact beyond git's own object store."""
import argparse,hashlib,json,lzma,subprocess
from pathlib import Path
PIN='4b3c39f0d51390fadbec9e7b0521d6777ab43c61'
BASE='experiments/knowledge_core_unification/blue_g11/'
def hash_(b):return hashlib.sha256(b).hexdigest()
def fetch(repo,out):
    out.mkdir(parents=True,exist_ok=True)
    def blob(path):return subprocess.check_output(['git','-C',str(repo),'show',PIN+':'+BASE+path])
    for seed in (4013,4019,4027):
        mb=blob(f'{seed}.manifest.json');m=json.loads(mb)
        require=m['seed']==seed
        if not require:raise ValueError('seed mismatch')
        chunks=[]
        for i,p in enumerate(m['parts']):
            if p['name']!=f'{seed}.raw.jsonl.xz.part{i:02d}':raise ValueError('part index')
            b=blob(f'evidence{seed}/'+p['name'])
            if len(b)!=p['bytes'] or hash_(b)!=p['sha256']:raise ValueError('part hash mismatch')
            chunks.append(b)
        z=b''.join(chunks)
        if len(z)!=m['compressed_bytes'] or hash_(z)!=m['compressed_sha256']:raise ValueError('stream hash mismatch')
        raw=lzma.decompress(z)
        if len(raw)!=m['raw_bytes'] or hash_(raw)!=m['raw_sha256']:raise ValueError('raw hash mismatch')
        (out/f'{seed}.raw.jsonl').write_bytes(raw)
        (out/f'{seed}.manifest.json').write_bytes(mb)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('repo',type=Path);p.add_argument('out',type=Path);a=p.parse_args();fetch(a.repo,a.out)
