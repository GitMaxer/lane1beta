import json,sys,hashlib
from pathlib import Path
a,b=(json.loads(Path(x).read_text()) for x in sys.argv[1:3])
def sha(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
assert a['result']==b['result']
print(sha(a['result']),sha(b['result']))
