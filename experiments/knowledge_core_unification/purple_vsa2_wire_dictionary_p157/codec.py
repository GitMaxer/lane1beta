"""Exact canonical point dictionary; verification remains P156 external pins."""
import json,struct,zlib
from ..purple_vsa2_snapshot_wire_p156.wire import canon,MAX,pairs,bad_constant
MAGIC=b'P157\x00';POINT=struct.Struct('<64d');HDR=struct.Struct('<II')

def zip_bound(data):
    if type(data) is not bytes or len(data)>MAX:raise ValueError('compressed bounds')
    d=zlib.decompressobj();out=d.decompress(data,MAX+1)
    if len(out)>MAX or not d.eof or d.unused_data or d.unconsumed_tail:raise ValueError('compressed extent')
    return out

def encode(blob):
    if type(blob) is not bytes or len(blob)>MAX:raise ValueError('wire bounds')
    o=json.loads(blob,object_pairs_hook=pairs,parse_constant=bad_constant)
    if canon(o)!=blob:raise ValueError('canonical wire')
    points=set()
    for lane in o['lanes']:
        for r in lane['rows']:
            for p in r[3]:
                if type(p) is not list or len(p)!=64:raise ValueError('point shape')
                points.add(POINT.pack(*p))
    table=tuple(sorted(points));idx={p:i for i,p in enumerate(table)}
    for lane in o['lanes']:
        for r in lane['rows']:r[3]=[idx[POINT.pack(*p)] for p in r[3]]
    meta=canon(o);out=MAGIC+HDR.pack(len(meta),len(table))+meta+b''.join(table)
    if len(out)>MAX:raise ValueError('dictionary bounds')
    return out

def decode(blob):
    if type(blob) is not bytes or len(blob)>MAX or len(blob)<len(MAGIC)+HDR.size or not blob.startswith(MAGIC):raise ValueError('dictionary extent')
    n,count=HDR.unpack_from(blob,len(MAGIC));off=len(MAGIC)+HDR.size
    if n==0 or off+n+count*POINT.size!=len(blob):raise ValueError('dictionary exact extent')
    meta=blob[off:off+n];data=blob[off+n:];o=json.loads(meta,object_pairs_hook=pairs,parse_constant=bad_constant)
    if canon(o)!=meta:raise ValueError('metadata canonical')
    table=[data[i*POINT.size:(i+1)*POINT.size] for i in range(count)]
    if table!=sorted(set(table)):raise ValueError('dictionary order/duplicate')
    # Admission bound before expanding repeated point IDs. The metadata
    # length conservatively overcounts the replaced integer IDs.
    values=[list(POINT.unpack(p)) for p in table]
    lengths=[len(canon(p)) for p in values]
    expanded=len(meta);used=set()
    for lane in o['lanes']:
        for r in lane['rows']:
            ids=r[3]
            if type(ids) is not list or any(type(i) is not int or not 0<=i<count for i in ids):raise ValueError('foreign point id')
            expanded+=sum(lengths[i] for i in ids)
            if expanded>MAX:raise ValueError("expanded wire admission bound")
            used.update(ids);r[3]=[values[i] for i in ids]
    if len(used)!=count:raise ValueError('unused dictionary point')
    out=canon(o)
    if len(out)>MAX:raise ValueError('expanded wire bounds')
    return out
