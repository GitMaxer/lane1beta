"""M168 deterministic bounded private source archive, strict restore.
Archive contains observed token-coordinate packets + lifecycle, not
learned fields. Independent cold rebuild from separately supplied and
pinned cue/projection geometry. Trusted receiver pins mandatory: a
self-consistent rehashed foreign archive is not authorization.
"""
import json,struct,zlib
from hashlib import sha256
from .corpus_context_bank import ContextBank,PackedPacket,Packet,_packet_rows
MAX_RAW=128*1024*1024
MAX_HEADER=4*1024*1024
MAX_PACKETS=10000
VERSION='orange.corpus.source.archive.v1'

def _json(obj):return json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def _hex(p):return type(p)is str and len(p)==64 and all(x in '0123456789abcdef' for x in p)

def export_source_archive(bank,*,expected_pin):
    if type(bank)is not ContextBank:raise ValueError('current corpus authority')
    with bank._lock:
        if bank.pin()!=expected_pin:raise ValueError('stale archive generation')
        packets=[];chunks=[]
        for role,rows in [('fit',bank._fit),('support',bank._support)]:
            for name,p in sorted(rows.items()):
                if name!=p.source:raise ValueError('source owner integrity')
                if type(p)is Packet:p=PackedPacket.observe(p.source,p.rows)
                if type(p)is not PackedPacket:raise ValueError('source packet type')
                # _packet_rows authenticates coordinates/pin at boundary.
                tuple(_packet_rows(p))
                packets.append(dict(role=role,source=p.source,pin=p.pin,rows=len(p.rows)))
                for b in p.rows:chunks.extend((struct.pack('<I',len(b)),b))
        hdr=dict(version=VERSION,owner_pin=bank.pin(),geometry_pin=bank._geometry,generation=bank._generation,retired=sorted(bank._retired),blocked=bank._blocked,diagnostic=bank.diagnostic_state(),policy=dict(radius=bank._radius,exponent=bank._exponent,shift=bank._shift,min_cos=bank._cos,min_margin=bank._margin,min_sources=bank._min_sources),packets=packets)
        raw=_json(hdr)
        if len(raw)>MAX_HEADER or len(packets)>MAX_PACKETS or sum(map(len,chunks))+4+len(raw)>MAX_RAW:raise ValueError('source archive budget')
        payload=struct.pack('<I',len(raw))+raw+b''.join(chunks);blob=zlib.compress(payload,level=6)
        return blob,sha256(blob).hexdigest()

def restore_source_archive(blob,keys,projection,*,expected_archive,expected_owner):
    if type(blob)is not bytes or len(blob)>MAX_RAW or not _hex(expected_archive) or not _hex(expected_owner) or sha256(blob).hexdigest()!=expected_archive:raise ValueError('trusted archive pin mismatch')
    try:
        d=zlib.decompressobj();raw=d.decompress(blob,MAX_RAW+1)
        if len(raw)>MAX_RAW or not d.eof or d.unused_data or d.unconsumed_tail:raise ValueError('bounded canonical compressed archive')
        if len(raw)<4:raise ValueError('archive header')
        hlen=struct.unpack_from('<I',raw)[0]
        if hlen>MAX_HEADER or hlen>len(raw)-4:raise ValueError('bounded header')
        h=json.loads(raw[4:4+hlen]);pos=4+hlen
        if _json(h)!=raw[4:pos] or h['version']!=VERSION or h['owner_pin']!=expected_owner:raise ValueError('canonical receipt or receiver mismatch')
        if type(h['packets'])is not list or len(h['packets'])>MAX_PACKETS:raise ValueError('source packet budget')
        fit=[];support=[];seen=set()
        for r in h['packets']:
            name,pin,role,num=r['source'],r['pin'],r['role'],r['rows']
            if type(name)is not str or not name or len(name)>1024 or name in seen or not _hex(pin) or role not in ('fit','support') or type(num)is not int or not 1<=num<=100000:raise ValueError('bounded source record')
            seen.add(name);rows=[]
            for _ in range(num):
                if pos+4>len(raw):raise ValueError('truncated row header')
                size=struct.unpack_from('<I',raw,pos)[0];pos+=4
                if size%4 or size>len(raw)-pos:raise ValueError('invalid row length')
                rows.append(raw[pos:pos+size]);pos+=size
            p=PackedPacket(name,tuple(rows),pin);tuple(_packet_rows(p));(fit if role=='fit' else support).append(p)
        if pos!=len(raw):raise ValueError('trailing archive bytes')
        if list(h['packets'])!=sorted(h['packets'],key=lambda r:(0 if r['role']=='fit' else 1,r['source'])):raise ValueError('canonical packet order')
        g,retired,blocked=h['generation'],h['retired'],h['blocked']
        if type(g)is not int or g<0 or type(retired)is not list or any(type(s)is not str or not s for s in retired) or retired!=sorted(set(retired)) or g<len(retired) or type(blocked)is not bool or set(retired)&{p.source for p in support} or bool(set(retired)&{p.source for p in fit})!=blocked:raise ValueError('invalid lifecycle')
        owner=ContextBank(keys,projection,fit,support,**h['policy'])
        if owner._geometry!=h['geometry_pin'] or list(owner.diagnostic_state())!=h['diagnostic']:raise ValueError('reconstructed geometry/source proof differs')
        with owner._lock:
            owner._generation=g;owner._retired=set(retired);owner._blocked=blocked;owner._issued.clear();owner._pin=owner._make_pin()
            if owner._pin!=expected_owner:raise ValueError('trusted receiver generation mismatch')
        return owner
    except (zlib.error,UnicodeError,KeyError,TypeError,struct.error,OverflowError) as e:raise ValueError('malformed source archive') from e
