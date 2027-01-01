"""Portable exact frozen candidate artifact. Does not install or load weights."""
import base64,json,argparse
from pathlib import Path
from hashlib import sha256
ROOT=Path(__file__).parent
def materialize():
 d=json.loads((ROOT/'raw_manifest.json').read_text())['actual_fit.candidate_local.pt']
 b=base64.b64decode((ROOT/'candidate_local.b64').read_text().strip(),validate=True)
 if len(b)!=d['bytes'] or sha256(b).hexdigest()!=d['sha256']:raise ValueError('frozen candidate file pin')
 return b
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('out',type=Path);a=p.parse_args();a.out.write_bytes(materialize())
