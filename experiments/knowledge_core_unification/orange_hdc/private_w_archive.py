"""Lossless bounded detached private float32 columns. No native state mutation."""
import hashlib,json,struct,zlib
import numpy as np
import torch
from native_flat_scope import require,t_sha
from cached_native_synaptic_bank import reconstructed_sha

MODES=('raw','absolute_zlib','xor_zlib','xor_byteplane','xor_bitplane')
MAX_COLS=4096
def sha(x):return hashlib.sha256(x).hexdigest()
def serialize_body(base,cols,values,mode):
    if mode=='raw':return values.contiguous().numpy().tobytes()
    x=values.detach().contiguous().numpy().view(np.uint32)
    if mode.startswith('xor'):x=np.bitwise_xor(x,base[:,cols].contiguous().numpy().view(np.uint32))
    if mode=='xor_byteplane':raw=x.view(np.uint8).reshape(-1,4).T.copy().tobytes()
    elif mode=='xor_bitplane':
        bits=((x.ravel()[None,:]>>np.arange(32,dtype=np.uint32)[:,None])&1).astype(np.uint8)
        raw=np.packbits(bits,axis=1,bitorder='little').tobytes()
    else:raw=x.tobytes()
    return zlib.compress(raw,6)
def restore_body(base,cols,body,mode,count):
    extent=count*4
    if mode=='raw':
        require(len(body)==extent,'exact raw payload length');raw=body
    else:
        expected=(32*((count+7)//8))if mode=='xor_bitplane'else extent
        o=zlib.decompressobj();raw=o.decompress(body,expected+1)
        require(len(raw)==expected and o.eof and not o.unused_data and not o.unconsumed_tail,'bounded exact compressed private payload')
    if mode=='xor_byteplane':x=np.frombuffer(raw,np.uint8).reshape(4,count).T.copy().view(np.uint32).reshape(516,len(cols))
    elif mode=='xor_bitplane':
        b=np.unpackbits(np.frombuffer(raw,np.uint8).reshape(32,-1),axis=1,bitorder='little',count=count).astype(np.uint32)
        x=np.bitwise_or.reduce(b<<np.arange(32,dtype=np.uint32)[:,None],axis=0).reshape(516,len(cols))
    else:x=np.frombuffer(raw,np.uint32).copy().reshape(516,len(cols))
    if mode.startswith('xor'):x=np.bitwise_xor(x,base[:,cols].contiguous().numpy().view(np.uint32))
    return torch.from_numpy(x.view(np.float32).copy())

def encode(base,cols,values,receipt,mode):
    require(mode in MODES and base.device.type=='cpu'and base.dtype==torch.float32 and base.shape==(516,50257)and base.is_contiguous(),'fixed native dense float32 base')
    require(type(receipt)is dict and set(receipt)=={'key','revision','source_sha','base_sha','cols_sha','values_sha','full_sha'}and type(receipt['key'])is str and type(receipt['revision'])is int and receipt['revision']>=0,'exact external archive receipt')
    require(type(cols)is torch.Tensor and cols.dtype==torch.int64 and cols.ndim==1 and 0<len(cols)<=MAX_COLS and bool(((cols>=0)&(cols<50257)).all())and bool((cols[1:]>cols[:-1]).all())and values.shape==(516,len(cols))and values.dtype==torch.float32 and values.device.type=='cpu','bounded ordered unique absolute private columns')
    require(t_sha(base)==receipt['base_sha']and t_sha(cols)==receipt['cols_sha']and t_sha(values)==receipt['values_sha']and reconstructed_sha(base,cols,values)==receipt['full_sha'],'exact received native private W receipt')
    indices=cols.numpy().astype('>i8').tobytes();body=serialize_body(base,cols,values,mode)
    header=json.dumps(dict(version=1,mode=mode,n=len(cols),receipt=receipt,body_sha=sha(body),indices_sha=sha(indices)),sort_keys=True,separators=(',',':')).encode()
    return b'ORPW1\0'+struct.pack('>I',len(header))+header+indices+body
def decode(base,archive,expected,archive_sha):
    require(type(archive)is bytes and 10<len(archive)<=16*1024*1024 and sha(archive)==archive_sha and archive[:6]==b'ORPW1\0','bounded exact outer archive pin')
    n=struct.unpack('>I',archive[6:10])[0];require(0<n<=4096 and 10+n<len(archive),'bounded private header')
    h=json.loads(archive[10:10+n]);require(type(h)is dict and set(h)=={'version','mode','n','receipt','body_sha','indices_sha'}and h['version']==1 and h['mode']in MODES and h['receipt']==expected and type(h['n'])is int and 0<h['n']<=MAX_COLS,'exact expected external source/revision receipt')
    require(base.shape==(516,50257)and base.dtype==torch.float32 and base.device.type=='cpu'and base.is_contiguous()and t_sha(base)==expected['base_sha'],'exact current receiver base')
    j=10+n+8*h['n'];require(j<len(archive),'bounded index and body')
    ib=archive[10+n:j];body=archive[j:];require(sha(ib)==h['indices_sha']and sha(body)==h['body_sha'],'exact private archive body/index hash')
    cols=torch.from_numpy(np.frombuffer(ib,dtype='>i8').astype(np.int64))
    require(bool(((cols>=0)&(cols<50257)).all())and bool((cols[1:]>cols[:-1]).all())and t_sha(cols)==expected['cols_sha'],'exact current index set')
    values=restore_body(base,cols,body,h['mode'],516*len(cols))
    require(t_sha(values)==expected['values_sha']and reconstructed_sha(base,cols,values)==expected['full_sha'],'exact full reconstructed private W')
    return cols,values
