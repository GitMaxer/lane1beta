"""M367 durable versioned typed segment manifest, commit marker last.
Base and ordered immutable segment files are fsynced first. A new numbered
manifest validates every file, predecessor and prefix, then is atomically
linked and directory-synced. Previous trusted manifest remains recoverable
if staging/commit fails; orphan segments are ignored. Receiver must have
trusted expected manifest digest/final pin, not scan for arbitrary latest.
Not live write-ahead or cross-owner durability.
"""
import json,zlib
from hashlib import sha256
from pathlib import Path
from .typed_source_journal import canonical,_MAGIC
from .typed_journal_segments import write_new_segment,recover_segments
_VERSION='orange.typed.manifest.v1'
_MAX=8*1024*1024
def _hex(p):return type(p)is str and len(p)==64 and all(x in '0123456789abcdef' for x in p)
def _sha(b):return sha256(b).hexdigest()
def manifest_bytes(*,sequence,base_archive,base_pin,segment_hashes,final_pin,parent=None):
    if type(sequence)is not int or sequence<0 or type(segment_hashes)is not tuple or len(segment_hashes)>100000 or not all(_hex(v) for v in (base_archive,base_pin,final_pin)+segment_hashes) or (sequence==0 and (parent is not None or segment_hashes or final_pin!=base_pin)) or (sequence>0 and (not _hex(parent) or not segment_hashes)):raise ValueError('bounded ordered commit manifest')
    b=canonical(dict(version=_VERSION,sequence=sequence,base_archive=base_archive,base_pin=base_pin,segment_hashes=list(segment_hashes),final_pin=final_pin,parent=parent))
    if len(b)>_MAX:raise ValueError('manifest byte bound')
    return b,_sha(b)
def parse_manifest(blob,*,expected_hash):
    if type(blob)is not bytes or len(blob)>_MAX or not _hex(expected_hash) or _sha(blob)!=expected_hash:raise ValueError('trusted manifest identity')
    try:d=json.loads(blob)
    except (UnicodeError,json.JSONDecodeError) as e:raise ValueError('invalid manifest') from e
    if type(d)is not dict or set(d)!=set(('version','sequence','base_archive','base_pin','segment_hashes','final_pin','parent')) or d['version']!=_VERSION or type(d['segment_hashes'])is not list:raise ValueError('canonical manifest')
    b,h=manifest_bytes(sequence=d['sequence'],base_archive=d['base_archive'],base_pin=d['base_pin'],segment_hashes=tuple(d['segment_hashes']),final_pin=d['final_pin'],parent=d['parent'])
    if b!=blob or h!=expected_hash:raise ValueError('noncanonical manifest')
    return d
def _read_bounded(path,limit):
    with open(path,'rb') as f:b=f.read(limit+1)
    if len(b)>limit:raise ValueError('bounded durable source file')
    return b
def _manifest_path(directory,seq):return Path(directory)/f'manifest-{seq:08d}'
def _segments(directory,d):
    root=Path(directory);base=_read_bounded(root/'base',64*1024*1024)
    if _sha(base)!=d['base_archive']:raise ValueError('base archive identity differs')
    parts=[]
    for i,h in enumerate(d['segment_hashes']):
        b=_read_bounded(root/f'seg-{i:08d}',_MAX)
        if _sha(b)!=h:raise ValueError('durable segment identity differs')
        parts.append(b)
    return base,tuple(parts)
def _bounded_json_compressed(blob,limit):
    z=zlib.decompressobj()
    try:raw=z.decompress(blob,limit+1)
    except zlib.error as e:raise ValueError('invalid durable component compression') from e
    if len(raw)>limit or not z.eof or z.unused_data or z.unconsumed_tail:raise ValueError('bounded durable component payload')
    try:d=json.loads(raw)
    except (UnicodeError,json.JSONDecodeError) as e:raise ValueError('invalid durable component JSON') from e
    if type(d)is not dict or canonical(d)!=raw:raise ValueError('noncanonical durable component')
    return d,raw
def _validate_header_chain(d,base,parts):
    i=len(_MAGIC)
    if not base.startswith(_MAGIC) or len(base)<i+40:raise ValueError('base source archive header')
    data,raw=_bounded_json_compressed(base[i+40:],64*1024*1024)
    if len(raw)!=int.from_bytes(base[i:i+8],'big') or sha256(raw).digest()!=base[i+8:i+40] or data.get('final_pin')!=d['base_pin'] or type(data.get('ops'))is not list:raise ValueError('base source anchor differs')
    pos=len(data['ops']);pin=d['base_pin'];atlas=data.get('atlas')
    for b in parts:
        x,_=_bounded_json_compressed(b,_MAX)
        if set(x)!=set(('version','anchor','atlas','start','end','pre','post','ops')) or x['version']!='orange.typed.segment.v1' or x['anchor']!=d['base_archive'] or x['atlas']!=atlas or type(x['start'])is not int or x['start']!=pos or x['pre']!=pin or type(x['end'])is not int or type(x['ops'])is not list or not 1<=len(x['ops'])<=4096 or x['end']-pos!=len(x['ops']):raise ValueError('noncontiguous durable source segment')
        for op in x['ops']:
            if type(op)is not dict or op.get('pre')!=pin or not _hex(op.get('post')):raise ValueError('noncontiguous durable transaction header')
            pin=op['post']
        if pin!=x['post']:raise ValueError('segment post header differs')
        pos=x['end']
    if pin!=d['final_pin']:raise ValueError('manifest final header differs')
def publish_manifest(directory,blob,*,expected_hash):
    d=parse_manifest(blob,expected_hash=expected_hash);seq=d['sequence']
    if seq:
        prev=parse_manifest(_read_bounded(_manifest_path(directory,seq-1),_MAX),expected_hash=d['parent'])
        if prev['sequence']!=seq-1 or prev['base_archive']!=d['base_archive'] or prev['base_pin']!=d['base_pin'] or len(prev['segment_hashes'])>=len(d['segment_hashes']) or d['segment_hashes'][:len(prev['segment_hashes'])]!=prev['segment_hashes']:raise ValueError('noncontiguous durable manifest history')
    # Verify all expected persisted component bytes before commit marker.
    base,parts=_segments(directory,d);_validate_header_chain(d,base,parts);write_new_segment(_manifest_path(directory,seq),blob,expected_hash)
def recover_manifest(atlas,directory,sequence,*,expected_hash,expected_final):
    if type(sequence)is not int or sequence<0:raise ValueError('bounded manifest sequence')
    d=parse_manifest(_read_bounded(_manifest_path(directory,sequence),_MAX),expected_hash=expected_hash)
    if d['sequence']!=sequence or d['final_pin']!=expected_final:raise ValueError('trusted final generation differs')
    base,parts=_segments(directory,d)
    return recover_segments(atlas,base,parts,base_archive=d['base_archive'],base_pin=d['base_pin'],expected_segments=tuple(d['segment_hashes']),expected_final=expected_final)
