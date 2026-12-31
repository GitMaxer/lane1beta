"""Local-only atomic complete-wave snapshots. No external pickle loading."""
import json,os,tempfile
from pathlib import Path
from hashlib import sha256

def canonical(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def file_sha(path):
 h=sha256()
 with path.open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def atomic(path,data):
 fd,name=tempfile.mkstemp(prefix=path.name+'.',dir=path.parent)
 try:
  with os.fdopen(fd,'wb') as f:f.write(data);f.flush();os.fsync(f.fileno())
  os.replace(name,path)
 finally:
  if os.path.exists(name):os.unlink(name)
class WaveJournal:
 def __init__(self,path,identity):
  self.path=Path(path);self.identity=json.loads(canonical(identity))
  if not self.path.parent.is_dir():raise ValueError('local existing directory required')
 def manifest(self):
  if not self.path.exists():return None
  env=json.loads(self.path.read_text());m=env['body']
  if sha256(canonical(m)).hexdigest()!=env['sha256'] or m['identity']!=self.identity:raise ValueError('wrong journal identity')
  name=m['filename'];expected=f'{self.path.name}.wave{m["wave"]}.{m["sha256"][:16]}.pt'
  if name!=expected or type(m['wave']) is not int or m['wave']<1:raise ValueError('bad generation')
  return m
 def save(self,wave,payload,torch):
  old=self.manifest()
  if type(wave) is not int or wave<1 or (old and wave!=old['wave']+1) or (not old and wave!=1):raise ValueError('nonconsecutive complete wave')
  fd,name=tempfile.mkstemp(prefix=self.path.name+'.snapshot.',dir=self.path.parent);os.close(fd);tmp=Path(name)
  try:
   torch.save(dict(identity=self.identity,wave=wave,payload=payload),tmp)
   with tmp.open('rb') as f:os.fsync(f.fileno())
   digest=file_sha(tmp);target=self.path.parent/f'{self.path.name}.wave{wave}.{digest[:16]}.pt';os.replace(tmp,target)
   m=dict(identity=self.identity,wave=wave,filename=target.name,sha256=digest);atomic(self.path,canonical(dict(body=m,sha256=sha256(canonical(m)).hexdigest())))
   # Old generation remains until new manifest is committed. Never delete on rejection.
   if old and old['filename']!=target.name:(self.path.parent/old['filename']).unlink(missing_ok=True)
  finally:tmp.unlink(missing_ok=True)
 def load(self,torch):
  m=self.manifest()
  if m is None:return None
  f=self.path.parent/m['filename']
  if not f.is_file() or file_sha(f)!=m['sha256']:raise ValueError('missing or altered local snapshot')
  # Only our verified, local generated snapshot is admissible here.
  value=torch.load(f,map_location='cpu',weights_only=False)
  if value['identity']!=self.identity or value['wave']!=m['wave']:raise ValueError('snapshot identity mismatch')
  return m['wave'],value['payload']
