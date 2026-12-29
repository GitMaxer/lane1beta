import argparse,json,hashlib
from pathlib import Path
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('meta',nargs='+',type=Path);a=p.parse_args()
 for f in a.meta:
  name=f.name.removesuffix('_meta.json');m=json.loads(f.read_text());m.update(trace=json.loads((f.parent/(name+'_training.json')).read_text()),snapshots=json.loads((f.parent/(name+'_snapshots.json')).read_text()))
  raw=(json.dumps({k:m[k] for k in m['key_order']},ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n').encode()
  assert hashlib.sha256(raw).hexdigest()==m['raw_sha256'];(f.parent/(name+'.json')).write_bytes(raw)
