"""Materialize only exact local git objects; no network, writes or ref updates."""
import argparse,hashlib,json,subprocess
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--dest',type=Path,required=True);a=p.parse_args()
pins=json.loads(Path(__file__).with_name('DEPS.json').read_text())
a.dest.mkdir(parents=True,exist_ok=True)
for pin in pins:
 data=subprocess.check_output(['git','-C',str(a.repo),'show',pin['ref']+':'+pin['path']])
 assert hashlib.sha256(data).hexdigest()==pin['sha256']
 assert hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()==pin['git_blob']
 path=a.dest/pin['name']
 if path.exists():assert path.read_bytes()==data
 else:path.write_bytes(data)
 print(pin['name'],pin['sha256'])
