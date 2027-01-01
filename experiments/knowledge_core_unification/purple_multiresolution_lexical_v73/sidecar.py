"""P73 exact observed lexical source lattice (detached, no authority or writer)."""
from __future__ import annotations
from dataclasses import dataclass
from bisect import bisect_right,bisect_left
import hashlib,json,struct,unicodedata
from pathlib import Path
from types import MappingProxyType
import regex
import numpy as np
from ziwago.app.tokenizer import _GPT2_BYTE_DECODER

MAX_TOKENS=4096;MAX_BYTES=65536;MAX_HEADER=4096;CONTROL=50256
MAGIC=b'P73\x01';MODES=('exact','flat_prefix','presented_only')
POLICY='p73-scalar-egc-lexeme-v2:'+regex.__version__+':ucd'+unicodedata.unidata_version
GRAPHEME=regex.compile(r'\X')
SCRIPT_NAMES=('Latin','Cyrillic','Greek','Han','Hiragana','Katakana','Hangul','Devanagari','Arabic','Hebrew','Thai','Bengali')
SCRIPTS=tuple((s,regex.compile(r'\p{Script='+s+r'}'))for s in SCRIPT_NAMES)


def require(c,m):
    if not c:raise ValueError(m)
def jam(x):return json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=True).encode('ascii')
def sha(x):return hashlib.sha256(x).hexdigest()
def hex64(x):return type(x)is str and len(x)==64 and all(c in '0123456789abcdef'for c in x)


class Codec:
    """Strict official GPT2 alphabet: controls/unknown IDs are never text."""
    __slots__=('pin','raw_tokens','_bytes','_sealed')
    def __setattr__(self,key,value):
        if getattr(self,'_sealed',False):raise AttributeError('immutable codec')
        object.__setattr__(self,key,value)
    def __init__(self,vocab_path,merges_path):
        raw=Path(vocab_path).read_bytes();merge=Path(merges_path).read_bytes()
        require(sha(raw)=='196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783' and sha(merge)=='1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5','pinned official assets')
        vocab=json.loads(raw);require(len(vocab)==50257 and all(type(v)is int for v in vocab.values()) and set(vocab.values())==set(range(50257)),'exact GPT2 vocabulary')
        self.pin=sha(jam([sha(raw),sha(merge),'gpt2-byte-alphabet-v1']))
        self.raw_tokens=MappingProxyType({v:k for k,v in vocab.items()})
        self._bytes=tuple(bytes(_GPT2_BYTE_DECODER[c]for c in self.raw_tokens[i])for i in range(CONTROL))
        require(all(self._bytes),'nonempty lexical token bytes');self._sealed=True
    def token_bytes(self,tid):
        require(type(tid)is int and 0<=tid<CONTROL,'unknown or control token refused')
        return self._bytes[tid]
    def observed(self,tokens):
        require(isinstance(tokens,(tuple,list))and 0<len(tokens)<=MAX_TOKENS,'bounded nonempty observed tokens')
        ids=tuple(tokens);chunks=[];ends=[0]
        for i in ids:
            b=self.token_bytes(i);chunks.append(b);ends.append(ends[-1]+len(b));require(ends[-1]<=MAX_BYTES,'bounded presented bytes')
        return ids,b''.join(chunks),tuple(ends)
    @property
    def shared_token_byte_payload(self):return sum(map(len,self._bytes))


@dataclass(frozen=True)
class Span:
    start:int;end:int;kind:str

@dataclass(frozen=True)
class Piece:
    token_ordinal:int;token_id:int;local_start:int;local_end:int

@dataclass(frozen=True)
class ScopeTicket:
    scope:str;packet_pin:str

@dataclass(frozen=True)
class SpanRef:
    """Record-local reference. Supplied scope is not an authenticated event."""
    scope:str;packet_pin:str;layer:str;index:int;start:int;end:int

@dataclass(frozen=True)
class Resolved:
    layer:str;start:int;end:int;kind:str
    content_sha:str;record_occurrence_sha:str
    raw:bytes;text:str|None
    original_range:tuple|None
    token_slices:tuple[Piece,...]
    token_ids:tuple[int,...]|None
    scalar_aligned:bool;grapheme_aligned:bool
    scripts:tuple[str,...]
    lexical_type:str|None


def grapheme_kind(x):
    if all(c.isspace()for c in x):return 'space'
    cats=[unicodedata.category(c)[0]for c in x]
    if any(c in 'LN'for c in cats) and all(c in 'LNM'or ch in '\u200c\u200d'for c,ch in zip(cats,x)):
        return 'lexeme'
    if all(c=='M'for c in cats):return 'mark'
    if cats[0]=='P':return 'punctuation'
    if cats[0]=='S':return 'symbol'
    if cats[0]=='C':return 'control'
    return 'other'


def lexical_type(text):
    cats={unicodedata.category(c)[0]for c in text}
    if 'L' in cats and 'N' in cats:return 'alphanumeric'
    if 'L' in cats:return 'alphabetic'
    if 'N' in cats:return 'numeric'
    return None


def script_tags(text):
    tags=set()
    for c in text:
        if unicodedata.category(c)[0]!='L':continue
        hits=[s for s,p in SCRIPTS if p.fullmatch(c)]
        tags.update(hits or ['Other'])
    return tuple(sorted(tags))


def strict_text(data):
    require(type(data)is bytes,'immutable raw bytes')
    try:return data.decode('utf-8','strict')
    except UnicodeDecodeError as e:raise ValueError('incomplete or invalid UTF8; lexical claim refused')from e


def provenance(mode,original,presented):
    if mode=='presented_only':
        require(original is None,'unavailable original must not be inferred')
        return None,None
    require(type(original)is bytes and 0<len(original)<=MAX_BYTES,'bounded original UTF8 bytes')
    txt=strict_text(original)
    if mode=='exact':
        require(original==presented,'exact original bytes mismatch')
        return 0,len(original)
    require(mode=='flat_prefix','declared source mode')
    stripped=txt.strip();require(bool(stripped),'empty native lexical source')
    require(presented==b' '+stripped.encode('utf-8'),'declared Flat strip/prefix mismatch')
    left=len(txt[:len(txt)-len(txt.lstrip())].encode('utf-8'))
    right=left+len(stripped.encode('utf-8'))
    require(original[left:right]==presented[1:],'exact original/presented byte map')
    return left,right


def partition(text):
    scalar=[0]
    for ch in text:scalar.append(scalar[-1]+len(ch.encode('utf-8')))
    scalars=tuple(Span(scalar[i],scalar[i+1],unicodedata.category(ch))for i,ch in enumerate(text))
    graphemes=[]
    for m in GRAPHEME.finditer(text):
        c=m.group();graphemes.append(Span(scalar[m.start()],scalar[m.end()],grapheme_kind(c)))
    units=[]
    for g in graphemes:
        if units and g.kind in ('space','lexeme')and units[-1].kind==g.kind:
            previous=units[-1];units[-1]=Span(previous.start,g.end,g.kind)
        else:units.append(g)
    for layer in (scalars,graphemes,units):
        require(bool(layer)and layer[0].start==0 and layer[-1].end==scalar[-1]
                and all(a.end==b.start for a,b in zip(layer,layer[1:])), 'exact contiguous Unicode partition')
    return scalars,tuple(graphemes),tuple(units)


class Sidecar:
    """Input-only immutable sidecar. Offsets in presented bytes, never implicit tokens."""
    __slots__=('codec','ids','presented','original','mode','scope','witness_kind','witness_sha','source_left','source_right',
               'token_ends','token_spans','scalar_spans','grapheme_spans','units','lexemes','scalar_ends','grapheme_ends',
               '_token_boundary','_scalar_boundary','_grapheme_boundary','_unit_lookup','_lexeme_lookup','source_content_sha',
               'presented_sha','token_stream_sha','_packet','packet_pin','_sealed')
    def __setattr__(self,key,value):
        if getattr(self,'_sealed',False):raise AttributeError('immutable source sidecar')
        object.__setattr__(self,key,value)
    def __init__(self,codec,ids,original,mode,scope,witness_kind='none',witness_sha=None):
        require(type(scope)is str and 0<len(scope)<=256 and scope.isascii(),'bounded external record scope')
        require(mode in MODES,'explicit provenance mode')
        require(witness_kind in ('none','native_q','history_seal') and ((witness_kind=='none' and witness_sha is None)or (witness_kind!='none' and hex64(witness_sha))),'opaque witness pin')
        ids,presented,ends=codec.observed(ids);txt=strict_text(presented)
        source_left,source_right=provenance(mode,original,presented)
        self.codec=codec;self.ids=ids;self.presented=presented;self.original=original;self.mode=mode;self.scope=scope
        self.witness_kind=witness_kind;self.witness_sha=witness_sha;self.source_left=source_left;self.source_right=source_right
        self.token_ends=ends;self.token_spans=tuple(Span(ends[i],ends[i+1],'token')for i in range(len(ids)))
        self.scalar_spans,self.grapheme_spans,self.units=partition(txt)
        self.lexemes=tuple(z for z in self.units if z.kind=='lexeme')
        self.scalar_ends=tuple([0]+[z.end for z in self.scalar_spans]);self.grapheme_ends=tuple([0]+[z.end for z in self.grapheme_spans])
        self._token_boundary=frozenset(ends);self._scalar_boundary=frozenset(self.scalar_ends);self._grapheme_boundary=frozenset(self.grapheme_ends)
        self._unit_lookup=MappingProxyType({(z.start,z.end):z for z in self.units});self._lexeme_lookup=MappingProxyType({(z.start,z.end):z for z in self.lexemes})
        self.source_content_sha=sha(original) if original is not None else None
        self.presented_sha=sha(presented)
        self.token_stream_sha=sha(b'P73-token-stream\x01'+bytes.fromhex(codec.pin)+struct.pack('<'+'H'*len(ids),*ids))
        self._packet=self._serialize();self.packet_pin=self._packet[-32:].hex();self._sealed=True
    def _header(self):
        return dict(version=1,policy=POLICY,codec=self.codec.pin,scope=self.scope,mode=self.mode,
                    n_ids=len(self.ids),raw_bytes=len(self.original)if self.original is not None else -1,
                    content_sha=self.source_content_sha,presented_sha=self.presented_sha,token_stream_sha=self.token_stream_sha,
                    witness_kind=self.witness_kind,witness_sha=self.witness_sha)
    def _serialize(self):
        header=jam(self._header());require(len(header)<=MAX_HEADER,'bounded header')
        b=MAGIC+struct.pack('>I',len(header))+header+struct.pack('<'+'H'*len(self.ids),*self.ids)+(self.original or b'')
        return b+hashlib.sha256(b).digest()
    def packet(self):return self._packet
    def ticket_fixture(self):return ScopeTicket(self.scope,self.packet_pin)
    def guard(self,t):require(type(t)is ScopeTicket and t.scope==self.scope and t.packet_pin==self.packet_pin,'stale or foreign source scope/pin')
    def layer(self,layer):
        views={'token':self.token_spans,'scalar':self.scalar_spans,'grapheme':self.grapheme_spans,'unit':self.units,'lexeme':self.lexemes}
        require(type(layer)is str and layer in views,'explicit source span level');return views[layer]
    def ref(self,layer,index,ticket):
        self.guard(ticket);spans=self.layer(layer);require(type(index)is int and 0<=index<len(spans),'span index')
        z=spans[index];return SpanRef(self.scope,self.packet_pin,layer,index,z.start,z.end)
    def pieces(self,start,end):
        require(type(start)is int and type(end)is int and 0<=start<end<=len(self.presented),'exact bounded byte span')
        i=bisect_right(self.token_ends,start)-1;out=[]
        while i<len(self.ids)and self.token_ends[i]<end:
            a=max(start,self.token_ends[i]);b=min(end,self.token_ends[i+1]);out.append(Piece(i,self.ids[i],a-self.token_ends[i],b-self.token_ends[i]));i+=1
        require(sum(p.local_end-p.local_start for p in out)==end-start,'exact token interval cover')
        return tuple(out)
    def piece_bytes(self,parts):
        out=[];previous=None
        for p in parts:
            require(type(p)is Piece and type(p.token_ordinal)is int and 0<=p.token_ordinal<len(self.ids)
                    and p.token_id==self.ids[p.token_ordinal],'exact piece source ordinal and token')
            b=self.codec.token_bytes(p.token_id)
            require(type(p.local_start)is int and type(p.local_end)is int and 0<=p.local_start<p.local_end<=len(b),'piece local extent')
            start=self.token_ends[p.token_ordinal]+p.local_start;end=self.token_ends[p.token_ordinal]+p.local_end
            require(previous is None or previous==start,'contiguous exact pieces');previous=end
            out.append(b[p.local_start:p.local_end])
        require(bool(out),'nonempty pieces');return b''.join(out)
    def original_range(self,start,end):
        if self.mode=='presented_only':return None
        if self.mode=='exact':return (start,end)
        # Synthetic leading space has no original coordinate, so do not claim
        # a fully original byte interval if it is included.
        if start==0:return None
        return (self.source_left+start-1,self.source_left+end-1)
    def _resolved(self,layer,start,end,kind,ordinal):
        parts=self.pieces(start,end);raw=self.presented[start:end];require(self.piece_bytes(parts)==raw,'exact source intersection')
        scalar_aligned=start in self._scalar_boundary and end in self._scalar_boundary
        graf_aligned=start in self._grapheme_boundary and end in self._grapheme_boundary
        text=strict_text(raw)if scalar_aligned else None
        align=start in self._token_boundary and end in self._token_boundary
        tids=tuple(p.token_id for p in parts)if align else None
        # Exact byte identity intentionally not normalized. Occurrence depends
        # on supplied scope+whole packet and position, not surface form.
        # The same exact source interval reached through different views is
        # one byte occurrence; layer and ordinal are view metadata only.
        occurrence=sha(jam([self.scope,self.packet_pin,start,end]))
        return Resolved(layer,start,end,kind,sha(raw),occurrence,raw,text,self.original_range(start,end),parts,tids,scalar_aligned,graf_aligned,
                        script_tags(text)if text is not None and graf_aligned else (),
                        lexical_type(text)if kind=='lexeme' and text is not None and graf_aligned else None)
    def resolve(self,ref,ticket):
        self.guard(ticket);require(type(ref)is SpanRef and ref.scope==self.scope and ref.packet_pin==self.packet_pin,'foreign span receipt')
        spans=self.layer(ref.layer);require(type(ref.index)is int and 0<=ref.index<len(spans),'span index')
        z=spans[ref.index];require(type(ref.start)is int and type(ref.end)is int and (ref.start,ref.end)==(z.start,z.end),'exact span receipt')
        return self._resolved(ref.layer,z.start,z.end,z.kind,ref.index)
    def by_range(self,start,end,qualifier,ticket):
        self.guard(ticket);require(type(start)is int and type(end)is int and 0<=start<end<=len(self.presented),'bounded byte span')
        if qualifier=='scalar':
            require(start in self._scalar_boundary and end in self._scalar_boundary,'split scalar refused')
        elif qualifier=='grapheme':
            require(start in self._grapheme_boundary and end in self._grapheme_boundary,'split grapheme refused')
        elif qualifier=='unit':require((start,end)in self._unit_lookup,'partial typed unit refused')
        elif qualifier=='lexeme':require((start,end)in self._lexeme_lookup,'partial/nonlexical unit refused')
        elif qualifier=='token':require(start in self._token_boundary and end in self._token_boundary,'partial token slice refused')
        elif qualifier!='raw':raise ValueError('explicit range qualifier')
        z=self._unit_lookup.get((start,end));kind=z.kind if z and qualifier in ('unit','lexeme')else qualifier
        return self._resolved(qualifier,start,end,kind,None)
    def orthographic(self,ref,ticket,mode='relative'):
        z=self.resolve(ref,ticket)
        require(ref.layer=='lexeme' and z.kind=='lexeme' and z.grapheme_aligned and z.text is not None,'complete lexical unit only')
        return orthographic_feature(z.text,mode)
    @classmethod
    def restore(cls,codec,data,ticket):
        require(type(ticket)is ScopeTicket and type(ticket.scope)is str and hex64(ticket.packet_pin),'external expected scope/pin')
        require(type(data)is bytes and len(MAGIC)+4+32<len(data)<=MAX_HEADER+MAX_TOKENS*2+MAX_BYTES+40,'bounded packet')
        body,digest=data[:-32],data[-32:];require(body.startswith(MAGIC)and hashlib.sha256(body).digest()==digest and digest.hex()==ticket.packet_pin,'exact packet digest')
        p=len(MAGIC)+4;n=int.from_bytes(body[len(MAGIC):p],'big');require(0<n<=MAX_HEADER and p+n<=len(body),'header extent')
        try:h=json.loads(body[p:p+n])
        except (json.JSONDecodeError,UnicodeDecodeError)as e:raise ValueError('malformed lexical header')from e
        keys={'version','policy','codec','scope','mode','n_ids','raw_bytes','content_sha','presented_sha','token_stream_sha','witness_kind','witness_sha'}
        require(type(h)is dict and set(h)==keys and jam(h)==body[p:p+n],'canonical header')
        require(type(h['version'])is int and h['version']==1 and h['policy']==POLICY and h['codec']==codec.pin and h['scope']==ticket.scope,'current codec/policy/scope')
        count=h['n_ids'];size=h['raw_bytes'];require(type(count)is int and 0<count<=MAX_TOKENS and type(size)is int and -1<=size<=MAX_BYTES,'bounded payload extent')
        require(len(body)==p+n+2*count+max(size,0),'exact packet extent')
        ids=list(struct.unpack('<'+'H'*count,body[p+n:p+n+2*count]));original=None if size==-1 else body[p+n+2*count:]
        obj=cls(codec,ids,original,h['mode'],h['scope'],h['witness_kind'],h['witness_sha'])
        require(obj.packet()==data,'recomputed byte/provenance/lattice exact')
        return obj


def orthographic_feature(text,mode='relative'):
    """Soft bounded hint only. NFC+casefold here deliberately never identity.

    This simplified hashed local-feature control is inspired by the literature,
    not its HRR/BEAGLE implementation or a semantic classifier.
    """
    require(mode in ('bag','relative','shuffled_relative'),'orthographic mode')
    norm=unicodedata.normalize('NFC',text).casefold()
    g=GRAPHEME.findall(norm);require(bool(g),'nonempty word-form')
    perm=sorted(range(len(g)),key=lambda i:hashlib.sha256(jam(['P73-pos-sham',len(g),i])).digest())
    feats=[]
    for i,c in enumerate(g):
        feats.append(('U',c,1.))
        if mode!='bag':
            j=i if mode=='relative' else perm[i]
            # Terminal distances capped at 3; positions intentionally soft.
            feats.extend([('L'+str(min(j,3)),c,.5),('R'+str(min(len(g)-1-j,3)),c,.5)])
        if i+1<len(g)and mode!='bag':feats.append(('B',c+'\x00'+g[i+1],.75))
    v=np.zeros(64,dtype=np.float32)
    for tag,c,w in feats:
        h=hashlib.blake2b(jam([tag,c]),digest_size=8,person=b'P73orth').digest();idx=h[0]&63;sign=1 if h[1]&1 else -1;v[idx]+=np.float32(sign*w)
    n=np.linalg.norm(v.astype(np.float64));return (v/n).astype(np.float32)if n else v
