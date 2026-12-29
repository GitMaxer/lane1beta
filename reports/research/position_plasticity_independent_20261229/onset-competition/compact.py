"""Publish scalar receipts and hashed history witnesses, not raw tensors."""
import argparse,hashlib,json
from pathlib import Path
from verify import verify
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 manifest=[]
 for f in a.paths:
  raw=f.read_bytes();doc=json.loads(raw);before=verify(doc)
  for row in doc['physical_role_first']:
   row['history_seals']=[z['seal'] for z in row['history']]
   row['history']=[z['text'] for z in row['history']]
  after=verify(doc);assert before==after
  doc['local_raw_sha256']=hashlib.sha256(raw).hexdigest()
  name=f.stem+'_compact.json';out=a.out/name;out.write_text(json.dumps(doc,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n')
  manifest.append((doc['local_raw_sha256'],f.name,hashlib.sha256(out.read_bytes()).hexdigest(),name))
 print(manifest)
