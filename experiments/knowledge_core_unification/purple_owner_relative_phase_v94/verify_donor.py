"""Verify exact public donor files before native/archival replay."""
from pathlib import Path
import argparse,hashlib,json
def verify(root):
 pin=json.loads((Path(__file__).parent/'DONOR_PINS.json').read_text())
 for f in pin['files']:
  b=(root/f['path']).read_bytes()
  if hashlib.sha256(b).hexdigest()!=f['sha256'] or hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()!=f['git_blob']:raise ValueError('donor source mismatch '+f['path'])
 return len(pin['files'])
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('checkout',type=Path);a=p.parse_args();print('verified donor files',verify(a.checkout))
