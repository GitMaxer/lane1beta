"""Reconstruct exact original plain JSON to a separate destination."""
import pathlib,json,hashlib,sys
here=pathlib.Path(__file__).parent;out=pathlib.Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True)
for name,m in json.loads((here/'RESULT_PARTS.json').read_text()).items():
 x=json.loads((here/m['metadata']).read_text());x['stages']=[row for p in m['stages'] for row in json.loads((here/p).read_text())]
 b=(json.dumps(x,indent=2)+'\n').encode()
 if hashlib.sha256(b).hexdigest()!=m['sha256'] or len(b)!=m['bytes']:raise ValueError('original byte mismatch: '+name)
 (out/name).write_bytes(b)
 print(name,len(b),m['sha256'])
