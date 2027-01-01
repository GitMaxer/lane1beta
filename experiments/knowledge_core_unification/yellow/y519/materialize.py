import gzip,base64,json,argparse
from pathlib import Path
from hashlib import sha256
ROOT=Path(__file__).parent
def materialize():
 d=json.loads((ROOT/'raw_manifest.json').read_text())['seal'];raw=gzip.decompress(base64.b64decode(''.join((ROOT/p).read_text().strip() for p in d['parts']),validate=True))
 if len(raw)!=d['bytes'] or sha256(raw).hexdigest()!=d['sha256']:raise ValueError('immutable calibrated committee seal mismatch')
 return raw
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('out',type=Path);a=p.parse_args();a.out.write_bytes(materialize())
