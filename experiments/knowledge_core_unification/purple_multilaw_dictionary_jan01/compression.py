"""Local-only ordinary compressed canonical baseline (opaque bytes never published).
All sizes include 40-byte explicit algorithm/raw length/raw SHA256 framing.
"""
from hashlib import sha256
from struct import pack,unpack
import zlib,gzip,lzma
from ..hkb.contract import require
from ..purple_multilaw_batch_jan01.exchange import MAX_WIRE
try:import zstandard as zstd
except ImportError:zstd=None
MODES=('zlib1','zlib6','zlib9','gzip6','xz3','xz6')+(()if zstd is None else('zstd1','zstd3','zstd9'))
MAGIC={m:('ZL'+m[-1]+'!').encode()if m.startswith('zlib')else ('ZS'+m[-1]+'!').encode()if m.startswith('zstd')else b'GZ6!'if m=='gzip6'else('XZ'+m[-1]+'!').encode()for m in MODES}
REVERSE={v:k for k,v in MAGIC.items()}
def frame(raw,mode):
    require(type(raw)is bytes and 0<len(raw)<=MAX_WIRE and mode in MODES,'bounded local compression control');level=int(mode[-1])
    if mode.startswith('zlib'):p=zlib.compress(raw,level)
    elif mode.startswith('gzip'):p=gzip.compress(raw,compresslevel=level,mtime=0)
    elif mode.startswith('xz'):p=lzma.compress(raw,preset=level)
    else:p=zstd.ZstdCompressor(level=level,write_content_size=True,write_checksum=True).compress(raw)
    return MAGIC[mode]+pack('<I',len(raw))+sha256(raw).digest()+p

def expand(blob):
    require(type(blob)is bytes and 40<len(blob)<=MAX_WIRE+65536 and blob[:4]in REVERSE,'bounded compression frame');mode=REVERSE[blob[:4]];n=unpack('<I',blob[4:8])[0];require(0<n<=MAX_WIRE,'bounded declared output');p=blob[40:]
    if mode.startswith(('zlib','gzip')):
        d=zlib.decompressobj(31 if mode.startswith('gzip')else zlib.MAX_WBITS);raw=d.decompress(p,n+1);require(d.eof and not d.unused_data and not d.unconsumed_tail,'exact single compressed member')
    elif mode.startswith('xz'):
        d=lzma.LZMADecompressor(memlimit=64<<20);raw=d.decompress(p,max_length=n+1);require(d.eof and not d.unused_data,'exact single XZ member')
    else:
        require(zstd.frame_content_size(p)==n,'exact Zstd declared size');raw=zstd.ZstdDecompressor().decompress(p,max_output_size=n,allow_extra_data=False)
    require(len(raw)==n and sha256(raw).digest()==blob[8:40],'exact expanded canonical payload');return raw
