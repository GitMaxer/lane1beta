"""Lossless split of scalar research receipts into transparent bounded JSON chunks."""
import argparse,json,hashlib
from pathlib import Path
KEYS=('events','trace','snapshots')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 for f in a.paths:
  raw=f.read_bytes();doc=json.loads(raw);meta={k:v for k,v in doc.items() if k not in KEYS};meta['key_order']=list(doc);meta['raw_sha256']=hashlib.sha256(raw).hexdigest()
  chunks={f.stem+'_meta.json':meta,**{f.stem+'_'+k+'.json':doc[k] for k in KEYS}}
  for n,obj in chunks.items():(a.out/n).write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n')
  m=json.loads((a.out/(f.stem+'_meta.json')).read_text());m.update({k:json.loads((a.out/(f.stem+'_'+k+'.json')).read_text()) for k in KEYS})
  exact=(json.dumps({k:m[k] for k in m['key_order']},ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n').encode()
  assert exact==raw
  print(f.name,meta['raw_sha256'],[(n,(a.out/n).stat().st_size) for n in chunks])
