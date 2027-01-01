"""Canonical strict ORPW1 cold receiver; same compatible bytes for valid files."""
import json,re,struct,zlib
from native_flat_scope import require
from private_w_archive import encode as old_encode,decode as old_decode,sha,MODES,MAX_COLS
FIELDS={'key','revision','source_sha','base_sha','cols_sha','values_sha','full_sha'}
HEX=re.compile(r'[a-f0-9]{64}\Z')
def receipt_ok(x):
    return type(x)is dict and set(x)==FIELDS and type(x['key'])is str and 0<len(x['key'])<=128 and type(x['revision'])is int and 0<=x['revision']<1<<63 and all(type(x[k])is str and HEX.fullmatch(x[k])for k in FIELDS-{'key','revision'})
def canon(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def encode(base,cols,values,receipt,mode):
    require(receipt_ok(receipt),'canonical independent source receipt')
    return old_encode(base,cols,values,receipt,mode)
def decode(base,archive,expected,archive_sha):
    require(receipt_ok(expected)and type(archive_sha)is str and HEX.fullmatch(archive_sha),'exact canonical independent source/outer receipt')
    require(type(archive)is bytes and 10<len(archive)<=16*1024*1024 and archive[:6]==b'ORPW1\0'and sha(archive)==archive_sha,'bounded exact outer archive')
    n=struct.unpack('>I',archive[6:10])[0];require(0<n<=4096 and 10+n<len(archive),'bounded exact canonical header')
    raw=archive[10:10+n]
    try:
        h=json.loads(raw)
        require(canon(h)==raw,'exact canonical unique JSON header')
        require(type(h)is dict and set(h)=={'version','mode','n','receipt','body_sha','indices_sha'}and type(h['version'])is int and h['version']==1 and type(h['mode'])is str and h['mode']in MODES and type(h['n'])is int and 0<h['n']<=MAX_COLS and receipt_ok(h['receipt'])and h['receipt']==expected and all(type(h[k])is str and HEX.fullmatch(h[k])for k in ('body_sha','indices_sha')),'exact canonical expected archive header')
        return old_decode(base,archive,expected,archive_sha)
    except (zlib.error,json.JSONDecodeError,UnicodeError,TypeError,KeyError,AttributeError,OverflowError)as e:raise ValueError('malformed private archive')from e
