"""Canonical externally pinned cold source projector palette; never learned W."""
from pathlib import Path
import hashlib,json,os,struct,tempfile,time,weakref,threading
from dataclasses import dataclass
import numpy as np
import torch
from native_flat_scope import require,t_sha
from fast_compact_tdr import fast_pin,E
from folded_transition_palette import Palette
from ziwago.cortex.spiking_language import SpikingLanguageLoop,require_quiescent_prediction_credit
from ziwago.cognition.language.coincidence_sll import CoincidenceLanguageLoop
MAGIC=b'LANE-TRANSITION-PALETTE\x01';MAX_HEADER=2_000_000;MAX_PAYLOAD=64*1024*1024
def j(x):return json.dumps(x,sort_keys=True,ensure_ascii=True,separators=(',',':'),allow_nan=False).encode('ascii')
def hexd(x):return type(x)is str and len(x)==64 and all(c in '0123456789abcdef'for c in x)
def full_matrix(p):
    n=p.shape[1];v=p.decode(0,n);require(t_sha(v)==p.transition_sha,'exact reconstructed native normalized transition')
    w=torch.zeros((516,n),dtype=torch.float32);w[128:384]=v;return w
def encode(p,e,ids,full_sha):
    require(type(p)is Palette and type(e)is E and type(ids)is tuple and 0<len(ids)<=65536 and len(ids)==p.shape[1]and all(type(t)is int and t>=0 for t in ids)and len(set(ids))==len(ids)and hexd(full_sha),'exact source palette inventory')
    require(t_sha(full_matrix(p))==full_sha,'exact source projector value receipt')
    arrays=[np.asarray(p.off,dtype='<i4'),np.asarray(p.pos,dtype='u1'),np.asarray(p.counts,dtype='u1'),np.asarray(p.ids,dtype='<u2'),np.asarray(p.palette,dtype='<u4')]
    source=fast_pin(e);payload=b''.join(a.tobytes(order='C')for a in arrays);head=j(dict(version=1,source=source,ids=list(ids),transition_sha=p.transition_sha,full_W_sha=full_sha,lengths=[int(a.size)for a in arrays]))
    require(len(head)<=MAX_HEADER and len(payload)<=MAX_PAYLOAD,'bounded cold palette frame')
    body=MAGIC+struct.pack('>I',len(head))+head+payload;digest=hashlib.sha256(body).digest();require(fast_pin(e)==source,'current source encoder unchanged')
    return body+digest,digest.hex()
def save(p,e,ids,full_sha,path):
    target=Path(path);require(not target.exists()and target.parent.is_dir(),'no-overwrite palette archive')
    raw,h=encode(p,e,ids,full_sha);tmp=None
    try:
        fd,tmp=tempfile.mkstemp(prefix='.palette-',dir=target.parent)
        with os.fdopen(fd,'wb')as f:f.write(raw);f.flush();os.fsync(f.fileno())
        os.link(tmp,target)
        fd=os.open(target.parent,os.O_RDONLY|getattr(os,'O_DIRECTORY',0))
        try:os.fsync(fd)
        finally:os.close(fd)
        return h,len(raw)
    finally:
        if tmp is not None:os.unlink(tmp)
@dataclass(frozen=True,slots=True)
class PreparedPalette:
    encoder:object;thread:int;source_sha:str;archive_sha:str;ids:tuple;transition_sha:str;full_W_sha:str;w:torch.Tensor
    def check(self,e,expected):
        require(type(e)is E and self.encoder()is e and threading.get_ident()==self.thread and expected==self.archive_sha and fast_pin(e)==self.source_sha,'exact current owner/external palette source')
        require(self.w.shape==(516,len(self.ids))and self.w.dtype==torch.float32 and self.w.device.type=='cpu'and self.w.is_contiguous()and t_sha(self.w)==self.full_W_sha,'immutable actual palette value proof')
def _parse(path,e,expected):
    require(hexd(expected)and type(e)is E,'explicit externally pinned source palette')
    p=Path(path);limit=len(MAGIC)+4+MAX_HEADER+MAX_PAYLOAD+32;require(p.is_file()and p.stat().st_size<=limit,'bounded source palette file')
    with p.open('rb')as f:raw=f.read(limit+1)
    require(len(MAGIC)+4+32<len(raw)<=limit,'bounded palette frame');body,d=raw[:-32],raw[-32:];require(hashlib.sha256(body).digest()==d and d.hex()==expected and body.startswith(MAGIC),'exact external palette commitment')
    n=struct.unpack('>I',body[len(MAGIC):len(MAGIC)+4])[0];require(0<n<=MAX_HEADER and len(body)>=len(MAGIC)+4+n,'bounded header');hraw=body[len(MAGIC)+4:len(MAGIC)+4+n];h=json.loads(hraw)
    require(j(h)==hraw and type(h)is dict and set(h)=={'version','source','ids','transition_sha','full_W_sha','lengths'}and type(h['version'])is int and h['version']==1 and h['source']==fast_pin(e)and hexd(h['transition_sha'])and hexd(h['full_W_sha']),'canonical exact current native source')
    ids=h['ids'];require(type(ids)is list and 0<len(ids)<=65536 and all(type(t)is int and t>=0 for t in ids)and len(set(ids))==len(ids),'bounded exact token order');N=len(ids);L=h['lengths']
    require(type(L)is list and len(L)==5 and all(type(a)is int and 0<=a<=16_000_000 for a in L)and L[0]==N+1 and L[1]==L[2]and L[3]==N and L[4]%9==0 and 1<=L[4]//9<=65536,'bounded array lengths')
    payload=body[len(MAGIC)+4+n:];require(len(payload)==sum(i*s for i,s in zip(L,(4,1,1,2,4))),'exact payload extent');arrays=[];at=0
    for length,dt in zip(L,('<i4','u1','u1','<u2','<u4')):
        a=np.frombuffer(payload,dtype=dt,count=length,offset=at);at+=a.nbytes;arrays.append(a.copy())
    off,pos,counts,pi,pal=arrays;pal=pal.reshape(-1,9)
    require(off[0]==0 and off[-1]==len(pos)and np.all(np.diff(off)>0)and np.all((counts>=1)&(counts<=8))and int(pi.max())<len(pal)and np.all(pal[:,0]==0) and np.isfinite(pal.view(np.float32)).all()and np.all(pal.view(np.float32)>=0),'exact palette CSR and numeric geometry')
    # No duplicates or noncanonical position ordering within each row.
    require(len(np.unique(pal,axis=0))==len(pal)and len(np.unique(pi))==len(pal),'canonical used deduplicated palettes')
    for i in range(N):require(np.all(np.diff(pos[off[i]:off[i+1]].astype(np.int32))>0)and np.all(pal[pi[i],counts[off[i]:off[i+1]]].view(np.float32)>0),'strict sorted unique positive residue bins')
    for a in(off,pos,counts,pi,pal):a.setflags(write=False)
    pp=Palette(off,pos,counts,pi,pal,(256,N),h['transition_sha'])
    return pp,h

def load(path,e,expected):
    pp,h=_parse(path,e,expected);ids=h['ids'];w=full_matrix(pp);require(t_sha(w)==h['full_W_sha'] and fast_pin(e)==h['source'],'exact materialized source projector')
    result=PreparedPalette(weakref.ref(e),threading.get_ident(),h['source'],expected,tuple(ids),h['transition_sha'],h['full_W_sha'],w);result.check(e,expected);return result
def apply(loop,e,prepared,expected):
    require(type(prepared)is PreparedPalette and type(loop)in(SpikingLanguageLoop,CoincidenceLanguageLoop)and type(e)is E and loop.d_features==516 and loop.learning_enabled and not loop.freeze_vocab_growth and not loop.token_ids and not loop.token_to_col and loop.token_vsa_initialized_count==0 and loop.w_projector.shape==(516,0),'fresh exact native palette receiver')
    require_quiescent_prediction_credit(loop,'cold palette projector')
    p=loop.token_code_provider;require(getattr(p,'__self__',None)is e and getattr(p,'__func__',None)is E.encode_token_id,'exact current native encoder-bound receiver')
    prepared.check(e,expected);ids=prepared.ids
    before=(loop.w_projector,loop.token_ids,loop.token_to_col,loop.token_vsa_initialized_count)
    try:
        loop.w_projector=prepared.w.clone();loop.token_ids=list(ids);loop.token_to_col={t:i for i,t in enumerate(ids)};loop.token_vsa_initialized_count=len(ids)
        require(t_sha(loop.w_projector)==prepared.full_W_sha,'exact published source projector');prepared.check(e,expected)
    except BaseException:loop.w_projector,loop.token_ids,loop.token_to_col,loop.token_vsa_initialized_count=before;raise
    return len(ids)
