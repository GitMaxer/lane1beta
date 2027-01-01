"""Lossless typed-receipt deduplication for physically captured matched arms.
Preserves each occurrence/owner/path and exact canonical raw bytes. Local only.
"""
from __future__ import annotations
import base64,hashlib,json,math,struct,zlib
from pathlib import Path
MAGIC=b'Y406RC01';REF='$y406_receipt';MAX=256*1024*1024
DTYPES={'<f4':4,'<i4':4,'<f8':8}

def sha(x):return hashlib.sha256(x).hexdigest()
def rawjson(x):return (json.dumps(x,indent=2,sort_keys=True,allow_nan=False)+'\n').encode()
def compact(x):return json.dumps(x,separators=(',',':'),sort_keys=True,allow_nan=False).encode()

def receipt(x):
    if set(x)!={'shape','dtype','sha256','base64'}:return None
    if x['dtype'] not in DTYPES or type(x['shape']) is not list or not 1<=len(x['shape'])<=3 or any(type(n) is not int or not 1<=n<=65536 for n in x['shape']):raise ValueError('invalid receipt metadata')
    n=math.prod(x['shape'])*DTYPES[x['dtype']]
    if n>MAX or not isinstance(x['base64'],str) or len(x['base64'])!=4*((n+2)//3):raise ValueError('invalid receipt length')
    b=base64.b64decode(x['base64'],validate=True)
    if len(b)!=n or sha(b)!=x['sha256'] or base64.b64encode(b).decode()!=x['base64']:raise ValueError('invalid receipt bytes')
    return b

def encode(files):
    """files is a sequence of distinct (logical name, canonical raw JSON bytes)."""
    pool=bytearray();index={};entries=[];manifest=[];occurrences=0;occurrence_bytes=0;seen=set()
    def walk(x):
        nonlocal occurrences,occurrence_bytes
        if type(x) is list:return [walk(v) for v in x]
        if type(x) is not dict:return x
        if REF in x:raise ValueError('reserved receipt reference')
        b=receipt(x)
        if b is not None:
            occurrences+=1;occurrence_bytes+=len(b);key=(x['dtype'],tuple(x['shape']),x['sha256'])
            i=index.get(key)
            if i is None:
                i=len(entries);index[key]=i;entries.append(dict(dtype=x['dtype'],shape=x['shape'],sha256=x['sha256'],offset=len(pool),size=len(b)));pool.extend(b)
                if len(pool)>MAX:raise ValueError('payload bound')
            else:
                e=entries[i]
                if bytes(pool[e['offset']:e['offset']+e['size']])!=b:raise ValueError('content hash collision')
            return {REF:i}
        return {k:walk(v) for k,v in x.items()}
    for name,b in files:
        if type(name) is not str or not name or name in seen or len(b)>MAX:raise ValueError('file identity/size')
        seen.add(name);doc=json.loads(b)
        if rawjson(doc)!=b:raise ValueError('input not canonical native JSON')
        manifest.append(dict(name=name,size=len(b),sha256=sha(b),tree=walk(doc)))
    if not manifest:raise ValueError('empty archive')
    skeleton=compact(dict(files=manifest,entries=entries,occurrences=occurrences,occurrence_bytes=occurrence_bytes))
    if len(skeleton)>MAX:raise ValueError('skeleton bound')
    z1=zlib.compress(skeleton,6);z2=zlib.compress(pool,6)
    header=MAGIC+struct.pack('>QQQQ',len(skeleton),len(pool),len(z1),len(z2))+bytes.fromhex(sha(skeleton))+bytes.fromhex(sha(pool))
    return header+z1+z2,dict(occurrences=occurrences,unique_receipts=len(entries),typed_occurrence_bytes=occurrence_bytes,unique_typed_bytes=len(pool),skeleton_bytes=len(skeleton),archive_bytes=len(header)+len(z1)+len(z2))

def _inflate(b,n):
    if not 0<=n<=MAX:raise ValueError('expanded section bound')
    z=zlib.decompressobj();out=z.decompress(b,n+1)
    if len(out)!=n or not z.eof or z.unused_data or z.unconsumed_tail:raise ValueError('invalid compressed section')
    return out

def decode(blob, *, expected=None):
    if len(blob)<104 or blob[:8]!=MAGIC:raise ValueError('archive header')
    n1,n2,k1,k2=struct.unpack('>QQQQ',blob[8:40]);h1=blob[40:72].hex();h2=blob[72:104].hex()
    if len(blob)!=104+k1+k2:raise ValueError('archive size')
    a=_inflate(blob[104:104+k1],n1);b=_inflate(blob[104+k1:],n2)
    if sha(a)!=h1 or sha(b)!=h2:raise ValueError('archive hash')
    m=json.loads(a);entries=m['entries'];values=[];seen=set();offset=0
    for e in entries:
        if type(e['offset']) is not int or type(e['size']) is not int or e['offset']!=offset or not 0<e['size']<=len(b)-offset:raise ValueError('noncanonical pool index')
        data=b[offset:offset+e['size']];offset+=e['size'];x=dict(dtype=e['dtype'],shape=e['shape'],sha256=e['sha256'],base64=base64.b64encode(data).decode())
        key=(e['dtype'],tuple(e['shape']),e['sha256'])
        if key in seen or receipt(x)!=data:raise ValueError('duplicate/invalid pool entry')
        seen.add(key);values.append(x)
    if offset!=len(b):raise ValueError('unclaimed pool bytes')
    occurrences=0;occurrence_bytes=0;used=set()
    def walk(x):
        nonlocal occurrences,occurrence_bytes
        if type(x) is list:return [walk(v) for v in x]
        if type(x) is not dict:return x
        if REF in x:
            i=x[REF]
            if set(x)!={REF} or type(i) is not int or not 0<=i<len(values):raise ValueError('invalid receipt reference')
            occurrences+=1;occurrence_bytes+=entries[i]['size'];used.add(i);return values[i].copy()
        return {k:walk(v) for k,v in x.items()}
    result=[];names=set()
    for f in m['files']:
        name=f['name']
        if type(name) is not str or not name or name in names:raise ValueError('duplicate/missing file identity')
        names.add(name);raw=rawjson(walk(f['tree']))
        if len(raw)!=f['size'] or sha(raw)!=f['sha256']:raise ValueError('reconstructed exact source mismatch')
        result.append((name,raw))
    if len(used)!=len(entries) or occurrences!=m['occurrences'] or occurrence_bytes!=m['occurrence_bytes'] or not result:raise ValueError('occurrence inventory mismatch')
    if expected is not None:
        if type(expected) is not dict or set(expected)!=names:raise ValueError('external file inventory mismatch')
        for name,raw in result:
            pin=expected[name]
            if type(pin) is not dict or set(pin)!={'size','sha256'} or type(pin['size']) is not int or len(raw)!=pin['size'] or sha(raw)!=pin['sha256']:
                raise ValueError('external raw file pin mismatch')
    return result
