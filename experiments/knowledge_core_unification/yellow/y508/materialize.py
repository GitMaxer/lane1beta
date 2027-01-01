"""Reconstruct the exact sealed FIT/CAL or held JSON bytes from portable
gzip/base64 parts. No network, no regeneration or changed threshold."""
import base64,gzip,json,argparse
from pathlib import Path
from hashlib import sha256
ROOT=Path(__file__).parent
def materialize(tag):
 m=json.loads((ROOT/'materialized_manifest.json').read_text())[tag]
 encoded=''.join((ROOT/p).read_text().strip() for p in m['parts']);raw=gzip.decompress(base64.b64decode(encoded,validate=True))
 if len(raw)!=m['bytes'] or sha256(raw).hexdigest()!=m['sha256']:raise ValueError('exact archived policy/evidence seal mismatch')
 return raw
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('tag',choices=['neutral_seal','neutral_held','trained_seal','trained_held']);p.add_argument('output',type=Path);a=p.parse_args();a.output.write_bytes(materialize(a.tag))
