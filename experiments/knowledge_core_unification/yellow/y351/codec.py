"""Lossless canonical packed-array tokens; preserve actual JSON bytes exactly."""
import base64,hashlib,re,struct,zlib
MAGIC=b'Y351PK1\x00'
TOKEN=re.compile(rb'"base64"\s*:\s*"([A-Za-z0-9+/=]+)"')
MAX_RAW=256*1024*1024
MAX_CONTAINER=512*1024*1024
def h(b):return hashlib.sha256(b).digest()
def encode(raw):
    raw=bytes(raw)
    if len(raw)>MAX_RAW:raise ValueError('raw receipt too large')
    blobs=[];lookup={};refs=[];skeleton=bytearray();last=0
    for m in TOKEN.finditer(raw):
        t=m.group(1)
        try:b=base64.b64decode(t,validate=True)
        except ValueError:continue
        if base64.b64encode(b)!=t:continue
        key=h(b);ids=lookup.get(key,[]);idx=next((i for i in ids if blobs[i]==b),None)
        if idx is None:idx=len(blobs);blobs.append(b);lookup.setdefault(key,[]).append(idx)
        st,en=m.span(1);skeleton.extend(raw[last:st]);refs.append((len(skeleton),idx));last=en
    skeleton.extend(raw[last:]);body=bytearray(MAGIC)
    body.extend(struct.pack('<QIII',len(raw),len(skeleton),len(refs),len(blobs)));body.extend(h(raw));body.extend(skeleton)
    for pos,idx in refs:body.extend(struct.pack('<II',pos,idx))
    for b in blobs:body.extend(struct.pack('<I',len(b)));body.extend(b)
    if len(body)>MAX_CONTAINER:raise ValueError('container too large')
    return zlib.compress(bytes(body),9),dict(raw_bytes=len(raw),tokens=len(refs),unique=len(blobs),skeleton_bytes=len(skeleton),binary_bytes=sum(map(len,blobs)),container_bytes=len(body))
def decode(blob):
    d=zlib.decompressobj();buf=d.decompress(blob,MAX_CONTAINER+1)
    if len(buf)>MAX_CONTAINER or d.unconsumed_tail or not d.eof or d.unused_data:raise ValueError('invalid compressed frame')
    if len(buf)<60 or buf[:8]!=MAGIC:raise ValueError('codec magic/header')
    size,sklen,nref,nb=struct.unpack_from('<QIII',buf,8);pin=buf[28:60];pos=60
    if size>MAX_RAW or sklen>size or nref>size//4 or nb>nref or pos+sklen+nref*8>len(buf):raise ValueError('frame bounds')
    sk=buf[pos:pos+sklen];pos+=sklen;refs=[]
    for _ in range(nref):
        off,idx=struct.unpack_from('<II',buf,pos);pos+=8
        if off>sklen or idx>=nb or (refs and off<refs[-1][0]):raise ValueError('reference bounds')
        refs.append((off,idx))
    blobs=[]
    for _ in range(nb):
        if pos+4>len(buf):raise ValueError('blob header')
        n,=struct.unpack_from('<I',buf,pos);pos+=4
        if pos+n>len(buf):raise ValueError('blob bounds')
        blobs.append(base64.b64encode(buf[pos:pos+n]));pos+=n
    if pos!=len(buf):raise ValueError('trailing container')
    out=bytearray();prev=0
    for off,idx in refs:
        out.extend(sk[prev:off]);out.extend(blobs[idx]);prev=off
        if len(out)>size:raise ValueError('raw bounds')
    out.extend(sk[prev:])
    if len(out)!=size or h(out)!=pin:raise ValueError('receipt integrity')
    return bytes(out)
