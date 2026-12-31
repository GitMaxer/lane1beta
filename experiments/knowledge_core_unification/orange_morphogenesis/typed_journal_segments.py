"""M360 bounded immutable incremental typed journal segments.
Seal one full base journal, then only newly committed in-memory ops.
Durability is established when ordered segment files and trusted manifest
are persisted; not a write-ahead or live owner rollback guarantee.
Recovery starts a fresh owner and refuses missing/reordered/corrupt chain.
"""
from hashlib import sha256
from pathlib import Path
import json,zlib,os,tempfile
from .typed_source_journal import TypedSourceJournal,canonical,_parse
_MAX=8*1024*1024
_VERSION='orange.typed.segment.v1'
def _sha(x):return sha256(x).hexdigest()
def _hex(p):return type(p)is str and len(p)==64 and all(x in '0123456789abcdef' for x in p)
def seal_segment(j,*,start,end,expected_pin,anchor_archive):
    if type(j)is not TypedSourceJournal or not _hex(anchor_archive) or type(start)is not int or type(end)is not int:raise ValueError('bounded segment policy')
    with j._lock,j.owner._lock:
        j._current(expected_pin)
        if not 0<=start<end<=len(j._ops) or end-start>4096:raise ValueError('bounded source transaction range')
        ops=j._ops[start:end];doc=dict(version=_VERSION,anchor=anchor_archive,atlas=j.owner.atlas.pin,start=start,end=end,pre=ops[0]['pre'],post=ops[-1]['post'],ops=ops);raw=canonical(doc)
        if len(raw)>_MAX:raise ValueError('segment payload bound')
        b=zlib.compress(raw,6);return b,_sha(b)
def write_new_segment(path,blob,expected_archive):
    if type(blob)is not bytes or _sha(blob)!=expected_archive:raise ValueError('trusted sealed segment')
    p=Path(path);fd,tmp=tempfile.mkstemp(prefix='.'+p.name+'.',dir=p.parent)
    try:
        with os.fdopen(fd,'wb') as f:f.write(blob);f.flush();os.fsync(f.fileno())
        os.link(tmp,p);dfd=os.open(p.parent,os.O_RDONLY)
        try:os.fsync(dfd)
        finally:os.close(dfd)
    finally:os.unlink(tmp)
def recover_segments(atlas,base_blob,segments,*,base_archive,base_pin,expected_segments,expected_final):
    if type(segments)is not tuple or type(expected_segments)is not tuple or len(segments)!=len(expected_segments) or len(segments)>100000 or not _hex(base_archive) or not _hex(expected_final):raise ValueError('bounded trusted segment manifest')
    j=TypedSourceJournal.restore(atlas,base_blob,expected_pin=base_pin,expected_archive=base_archive)
    for blob,digest in zip(segments,expected_segments):
        if type(blob)is not bytes or len(blob)>_MAX or not _hex(digest) or _sha(blob)!=digest:raise ValueError('segment identity differs')
        try:
            z=zlib.decompressobj();raw=z.decompress(blob,_MAX+1)
            if len(raw)>_MAX or not z.eof or z.unused_data or z.unconsumed_tail:raise ValueError('bounded segment')
            d=json.loads(raw)
        except (zlib.error,UnicodeError,json.JSONDecodeError) as e:raise ValueError('malformed segment') from e
        if type(d)is not dict or set(d)!=set(('version','anchor','atlas','start','end','pre','post','ops')) or canonical(d)!=raw or d['version']!=_VERSION or d['anchor']!=base_archive or d['atlas']!=atlas.pin or type(d['start'])is not int or d['start']!=len(j._ops) or type(d['end'])is not int or d['pre']!=j.owner.pin() or type(d['ops'])is not list or not 1<=len(d['ops'])<=4096 or d['end']-d['start']!=len(d['ops']):raise ValueError('missing or mixed source segment')
        for op in d['ops']:
            if type(op)is not dict or op.get('pre')!=j.owner.pin():raise ValueError('broken source transaction chain')
            action=op.get('action')
            if action=='admit' and set(op)=={'action','pre','post','record'}:q=j.admit(_parse(op['record']),expected_pin=op['pre'])
            elif action=='replace' and set(op)=={'action','pre','post','record','expected_source'}:q=j.replace(_parse(op['record']),expected_pin=op['pre'],expected_source=op['expected_source'])
            elif action=='revoke' and set(op)=={'action','pre','post','subject','role','target','expected_source'}:q=j.revoke(op['subject'],op['role'],op['target'],expected_pin=op['pre'],expected_source=op['expected_source'])
            else:raise ValueError('unsupported segment transaction')
            if q!=op['post']:raise ValueError('source transaction identity differs')
        if j.owner.pin()!=d['post']:raise ValueError('segment post pin differs')
    if j.owner.pin()!=expected_final:raise ValueError('incomplete final source history')
    return j
