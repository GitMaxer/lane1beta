"""Reconstruct original exact transparent row arrays locally."""
from pathlib import Path
import hashlib,json,sys
def main():
 here=Path(__file__).parent;manifest=json.loads((here/'HELD_PARTS.json').read_text());out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True)
 for name,item in manifest.items():
  rows=[]
  for p in item['parts']:
   b=(here/p['path']).read_bytes()
   if len(b)!=p['bytes']or hashlib.sha256(b).hexdigest()!=p['sha256']:raise ValueError('bad part')
   rows.append(json.loads(b))
  raw=(json.dumps(rows,indent=2)+'\n').encode()
  if len(raw)!=item['original_bytes']or hashlib.sha256(raw).hexdigest()!=item['original_sha256']:raise ValueError('bad assembly')
  (out/name).write_bytes(raw)
if __name__=='__main__':main()
