"""Reproduce the exact documented UTF8 LZW16 reset-code transport."""
import sys,hashlib,gzip,struct,base64
from pathlib import Path
p=Path(sys.argv[1]);b=p.read_bytes();assert hashlib.sha256(b).hexdigest()==sys.argv[2]
raw=base64.b64decode(b,validate=True);codes=struct.unpack('>'+str(len(raw)//2)+'H',raw)
d={i:bytes([i])for i in range(256)};n=256;w=None;out=bytearray()
for k in codes:
 if k==65535:d={i:bytes([i])for i in range(256)};n=256;w=None;continue
 v=d[k]if k in d else w+w[:1] if k==n and w is not None else None
 assert v is not None
 out.extend(v)
 if w is not None and n<65535:d[n]=w+v[:1];n+=1
 w=v
assert hashlib.sha256(out).hexdigest()==sys.argv[3],hashlib.sha256(out).hexdigest()
dest=p.with_suffix('.json.gz');dest.write_bytes(gzip.compress(out,compresslevel=9,mtime=0));print(len(out),dest.stat().st_size)
