"""P93 versioned exact streaming directory transport for a native checkpoint.
Legacy native bytes unchanged, external lexical/role evidence remains separate.
External manifest digest is required; this is integrity, not authentication.
"""
from __future__ import annotations
import hashlib,json,os,tempfile
from pathlib import Path
import zstandard as zstd

SCHEMA='p93.native-checkpoint-envelope.v1';MODES=('canonical','compact')
MAX_NATIVE=8*1024**3;MAX_METADATA=1024**2;MAX_ATTACHMENT=256*1024;MAX_MANIFEST=64*1024;CHUNK=1024*1024
ATTACHMENTS=tuple([f'observed_{i:02d}.bin'for i in range(12)]+['detached_archive_frame.bin'])

def req(c,m):
    if not c:raise ValueError(m)
def jam(x):return json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=True,allow_nan=False).encode('ascii')
def sha(x):return hashlib.sha256(x).hexdigest()
def hex64(x):return type(x)is str and len(x)==64 and all(c in '0123456789abcdef'for c in x)
def file_sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb')as f:
        while b:=f.read(CHUNK):h.update(b)
    return h.hexdigest()
def info(path,maxsize):
    p=Path(path);req(p.is_file()and not p.is_symlink()and 0<p.stat().st_size<=maxsize,'bounded regular file: '+p.name)
    return {'size':p.stat().st_size,'sha256':file_sha(p)}
def verify_file(path,receipt,maxsize):
    req(type(receipt)is dict and set(receipt)=={'size','sha256'}and type(receipt['size'])is int and 0<receipt['size']<=maxsize and hex64(receipt['sha256']),'exact bounded file receipt')
    req(info(path,maxsize)==receipt,'file extent/content mismatch: '+Path(path).name)

def write_stream(reader,dest,limit):
    h=hashlib.sha256();n=0
    with dest.open('xb')as out:
        while block:=reader.read(CHUNK):
            n+=len(block);req(n<=limit,'bounded streaming plaintext');h.update(block);out.write(block)
        out.flush();os.fsync(out.fileno())
    return {'size':n,'sha256':h.hexdigest()}


def owner_fields(meta):
    req(type(meta)is dict and type(meta.get('native_owner'))is dict,'native owner metadata')
    native=meta['native_owner'];fields={'strict_owner_sha':native['strict_owner_sha'],'records_sha':native['records_sha'],
        'runtime_source_sha':meta['native_source_sha'],'tokenizer_sha':meta['tokenizer_sha'],'checkpoint_schema_version':meta['checkpoint_schema_version'],'runtime_version':native['runtime_version']}
    req(all(hex64(fields[k])for k in ('strict_owner_sha','records_sha','runtime_source_sha','tokenizer_sha')),'exact owner/source identity digests')
    req(fields['checkpoint_schema_version']=='ziwago.checkpoint.v16.2' and type(fields['runtime_version'])is int and fields['runtime_version']==19,'exact native checkpoint/runtime versions')
    # Manifest references the complete metadata bytes which include exact UTC
    # literals and pair-record dictionaries. No timestamp field omitted.
    provenance=native['provenance'];req(type(provenance)is list and len(provenance)==12 and all(type(r['observed_at'])is str and r['observed_at']==r['record']['observed_at'] for r in provenance),'observed-at provenance exact')
    return fields


def pack(capture,dest,mode):
    capture=Path(capture);dest=Path(dest);req(mode in MODES and not dest.exists(),'fresh envelope/mode')
    native=capture/'native_legacy.pt';native_info=info(native,MAX_NATIVE)
    metadata_path=capture/'owner_metadata.json';metadata_info=info(metadata_path,MAX_METADATA);metadata_bytes=metadata_path.read_bytes();meta=json.loads(metadata_bytes)
    fields=owner_fields(meta);req(meta['native_file_sha']==native_info['sha256']and meta['native_file_size']==native_info['size'],'native metadata file pin')
    source=capture/('attachments_'+mode);attachment_info={n:info(source/n,MAX_ATTACHMENT)for n in ATTACHMENTS}
    dest.mkdir(parents=True,exist_ok=False);name='native.pt'if mode=='canonical'else 'native.pt.zst'
    with native.open('rb')as inp:
        if mode=='canonical':req(write_stream(inp,dest/name,MAX_NATIVE)==native_info,'exact raw legacy copy')
        else:
            with (dest/name).open('xb')as out:
                c=zstd.ZstdCompressor(level=3,threads=0,write_checksum=True)
                with c.stream_writer(out,closefd=False)as stream:
                    while b:=inp.read(CHUNK):stream.write(b)
                out.flush();os.fsync(out.fileno())
    native_transport=info(dest/name,MAX_NATIVE)
    (dest/'owner_metadata.json').write_bytes(metadata_bytes)
    folder=dest/'attachments';folder.mkdir()
    for n in ATTACHMENTS:
        with (source/n).open('rb')as inp:req(write_stream(inp,folder/n,MAX_ATTACHMENT)==attachment_info[n],'exact attachment copy')
    manifest={'schema':SCHEMA,'mode':mode,'native_filename':name,'native_codec':'none'if mode=='canonical'else 'zstd-l3',
              'native_plain':native_info,'native_transport':native_transport,'owner_metadata':metadata_info,'owner_fields':fields,'attachments':attachment_info,
              'scope':'legacy native bytes + external source provenance + detached archived role fixture; distinct authority domains'}
    raw=jam(manifest);req(len(raw)<=MAX_MANIFEST,'bounded envelope manifest')
    (dest/'manifest.json').write_bytes(raw)
    return {'manifest_pin':sha(raw),'manifest':manifest,'native_transport_bytes':native_transport['size'],'native_plain_bytes':native_info['size'],
            'metadata_bytes':metadata_info['size'],'attachment_bytes':sum(r['size']for r in attachment_info.values()),'manifest_bytes':len(raw),
            'total_bytes':native_transport['size']+metadata_info['size']+sum(r['size']for r in attachment_info.values())+len(raw)}


def validate(dest,expected_manifest_pin,expected_owner_sha):
    dest=Path(dest);req(hex64(expected_manifest_pin)and hex64(expected_owner_sha),'independent expected manifest and owner digest')
    mp=dest/'manifest.json';req(mp.is_file()and not mp.is_symlink()and 0<mp.stat().st_size<=MAX_MANIFEST,'bounded manifest path')
    raw=mp.read_bytes();req(sha(raw)==expected_manifest_pin,'expected manifest digest')
    try:m=json.loads(raw)
    except (ValueError,UnicodeError)as e:raise ValueError('invalid manifest')from e
    keys={'schema','mode','native_filename','native_codec','native_plain','native_transport','owner_metadata','owner_fields','attachments','scope'}
    req(type(m)is dict and set(m)==keys and jam(m)==raw and m['schema']==SCHEMA and m['mode']in MODES,'exact manifest schema')
    req((m['native_filename'],m['native_codec'])==(('native.pt','none')if m['mode']=='canonical'else('native.pt.zst','zstd-l3')),'exact native format')
    req(type(m['attachments'])is dict and set(m['attachments'])==set(ATTACHMENTS),'exact external source attachment inventory')
    req(type(m['native_plain'])is dict and set(m['native_plain'])=={'size','sha256'}and type(m['native_plain']['size'])is int and 0<m['native_plain']['size']<=MAX_NATIVE and hex64(m['native_plain']['sha256']),'bounded expected native bytes')
    req(set(p.name for p in dest.iterdir())=={'manifest.json','owner_metadata.json','attachments',m['native_filename']},'unexpected envelope members')
    folder=dest/'attachments';req(folder.is_dir()and not folder.is_symlink()and set(p.name for p in folder.iterdir())==set(ATTACHMENTS),'exact attachment files')
    verify_file(dest/'owner_metadata.json',m['owner_metadata'],MAX_METADATA);meta=json.loads((dest/'owner_metadata.json').read_bytes())
    req(owner_fields(meta)==m['owner_fields']and m['owner_fields']['strict_owner_sha']==expected_owner_sha and meta['native_file_size']==m['native_plain']['size']and meta['native_file_sha']==m['native_plain']['sha256'],'exact owner provenance and legacy file identity')
    for n in ATTACHMENTS:verify_file(folder/n,m['attachments'][n],MAX_ATTACHMENT)
    verify_file(dest/m['native_filename'],m['native_transport'],MAX_NATIVE)
    return m,meta


def unpack(dest,target,expected_manifest_pin,expected_owner_sha):
    dest=Path(dest);target=Path(target);req(not target.exists()and target.parent.is_dir(),'fresh native restore file')
    m,meta=validate(dest,expected_manifest_pin,expected_owner_sha)
    fd,tmp=tempfile.mkstemp(prefix='.p93-restore-',dir=target.parent);os.close(fd);tmp=Path(tmp);tmp.unlink()
    try:
        with (dest/m['native_filename']).open('rb')as f:
            if m['native_codec']=='none':receipt=write_stream(f,tmp,m['native_plain']['size'])
            else:
                d=zstd.ZstdDecompressor()
                with d.stream_reader(f,read_across_frames=True,closefd=False)as reader:receipt=write_stream(reader,tmp,m['native_plain']['size'])
        req(receipt==m['native_plain'],'exact recovered legacy checkpoint')
        # Atomic no-overwrite target; preserve actual original file bytes.
        os.link(tmp,target)
    finally:
        if tmp.exists():tmp.unlink()
    return m,meta
