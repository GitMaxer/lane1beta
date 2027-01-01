"""Detached byte-exact lexical BPE span content policy for CA3.

No new token IDs, source lookup, answer inference, runtime mutation or bank
migration. The caller supplies the actual tokenizer raw ID→byte alphabet.
"""
from dataclasses import dataclass
from hashlib import sha256
from numbers import Integral
import json,unicodedata as ud

VERSION='yellow.ca3.lexical-spans.v1'
# General lexical connectors, only internal between core characters unless
# explicitly a signed number or identifier prefix. Not an identifier whitelist.
INNER=frozenset("-_‐‑‒–—'’./:@+")
NUMERIC_PREFIX=frozenset('+-−.')
IDENTIFIER_PREFIX=frozenset('@#')


def _hash(obj):return sha256(json.dumps(obj,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def _category(c):return ud.category(c)
def _core(c):return _category(c)[0] in 'LNM'
def _number(c):return _category(c)[0]=='N'
def _base(c):return _category(c)[0] in 'LN'


@dataclass(frozen=True)
class TokenPiece:
    index:int
    token_id:int
    start:int
    end:int
    raw:bytes
    owner:int|None
    selected:bool


@dataclass(frozen=True)
class Lexeme:
    index:int
    start:int
    end:int
    text:str
    kind:str
    retained:bool
    token_indices:tuple[int,...]


@dataclass(frozen=True)
class SpanPlan:
    version:str
    tokenizer_sha:str
    policy_sha:str
    text:str
    raw_sha:str
    pieces:tuple[TokenPiece,...]
    lexemes:tuple[Lexeme,...]
    selected_ids:tuple[int,...]
    selected_positions:tuple[int,...]

    def original_bytes(self):return b''.join(p.raw for p in self.pieces)
    def original_ids(self):return tuple(p.token_id for p in self.pieces)
    def selected_bytes(self):return b''.join(self.pieces[i].raw for i in self.selected_positions)


def policy_digest(stop_words,special_ids=(50256,)):
    words=tuple(sorted(set(stop_words)))
    if any(not isinstance(s,str) or not s for s in words):raise ValueError('explicit stop-word policy')
    specials=tuple(sorted(set(special_ids)))
    if any(type(i) is not int or i<0 for i in specials):raise ValueError('explicit special token exclusion')
    return _hash([VERSION,ud.unidata_version,words,specials,sorted(INNER),sorted(NUMERIC_PREFIX),sorted(IDENTIFIER_PREFIX),'ordinary-min-len3-lower','comma-between-numeric-only','strict-utf8-no-control-format','single-owner-token-boundary'])


def tokenizer_digest(id_to_raw,byte_decoder,*,asset_sha=None):
    """Version exact tokenizer alphabet, full vocabulary and optional assets.

    Asset SHA should bind actual vocab+merge files separately in production.
    Raw ID→token alphabet digest is deterministic independent of dictionary order.
    """
    if any(type(i) is not int or i<0 or not isinstance(v,str) or not v for i,v in id_to_raw.items()):raise ValueError('exact tokenizer vocabulary')
    if len(set(id_to_raw.values()))!=len(id_to_raw) or any(not isinstance(c,str) or len(c)!=1 or type(b) is not int or not 0<=b<=255 for c,b in byte_decoder.items()) or len(byte_decoder)!=256 or len(set(byte_decoder.values()))!=256:raise ValueError('unique GPT2 byte alphabet')
    return _hash([sorted(id_to_raw.items()),sorted(byte_decoder.items()),asset_sha])


def _lexical(text,stop):
    """Return disjoint char spans of complete lexical units.

    Marks attach to their preceding core. Internal single connectors bind
    adjacent lexical pieces; comma only when numeric on both sides. Outer
    punctuation is not a content token. Prefix sign/dot before a number and
    @/# before a lexical entity are explicit general rules.
    """
    spans=[];i=0;n=len(text)
    while i<n:
        c=text[i];cat=_category(c)
        if cat=='Cc' and not c.isspace() or cat in ('Cf','Cs','Co','Cn'):
            raise ValueError('ambiguous control/format/private/unassigned character')
        if cat.startswith('M'):raise ValueError('orphan combining mark')
        pref=(i+1<n and (i==0 or not _core(text[i-1])) and ((c in NUMERIC_PREFIX and _number(text[i+1])) or (c in IDENTIFIER_PREFIX and _base(text[i+1]))))
        if not _base(c) and not pref:i+=1;continue
        start=i;special=bool(pref)
        if pref:i+=1
        while i<n:
            if _core(text[i]):
                special=special or _number(text[i]);i+=1;continue
            if i+1<n and i>start and _core(text[i-1]) and _base(text[i+1]) and (text[i] in INNER or text[i]==',' and _number(text[i-1]) and _number(text[i+1])):
                special=True;i+=1;continue
            break
        value=text[start:i];kind='compound_or_numeric' if special else 'ordinary'
        # Complete ordinary words preserve stock stopword/min-length policy;
        # all constituent BPE pieces of a retained complete word remain.
        retained=special or len(value)>=3 and value.lower() not in stop
        spans.append((start,i,value,kind,retained))
    return spans


def plan_spans(token_ids,id_to_raw,byte_decoder,stop_words,*,tokenizer_sha,expected_bytes=None,special_ids=(50256,)):
    """Byte-exact lexical grouping and subsequence of original IDs.

    Combined UTF-8 is decoded strictly *after* joining all BPE bytes; an
    individual token may split a multibyte character. All byte boundaries are
    preserved. Token crossing multiple lexical spans, or lexical plus outer
    punctuation in the same indivisible token, is refused. Leading/trailing
    whitespace on a lexical token is attributable; no token split/re-encode.
    """
    if not isinstance(tokenizer_sha,str) or len(tokenizer_sha)!=64 or any(c not in '0123456789abcdef' for c in tokenizer_sha):raise ValueError('pinned tokenizer digest')
    stop=frozenset(stop_words);special_ids=tuple(special_ids);pd=policy_digest(stop,special_ids)
    ids=tuple(token_ids)
    if len(ids)>65536:raise ValueError('bounded input token count')
    raw=[];offsets=[];cursor=0
    for token in ids:
        if isinstance(token,bool) or not isinstance(token,Integral) or token<0 or token in special_ids or token not in id_to_raw:raise ValueError('invalid or special token ID')
        alphabet=id_to_raw[int(token)]
        try:b=bytes(byte_decoder[c] for c in alphabet)
        except (KeyError,ValueError,TypeError) as e:raise ValueError('non-tokenizer byte piece') from e
        if not b:raise ValueError('empty byte piece')
        raw.append(b);offsets.append((cursor,cursor+len(b)));cursor+=len(b)
        if cursor>2**21:raise ValueError('bounded encoded byte stream')
    blob=b''.join(raw)
    if expected_bytes is not None and (type(expected_bytes) is not bytes or expected_bytes!=blob):raise ValueError('encoded byte stream does not match expected canonical text')
    try:text=blob.decode('utf-8',errors='strict')
    except UnicodeDecodeError as e:raise ValueError('malformed combined UTF-8') from e
    # Unicode char→byte boundaries, including exact split multi-byte pieces.
    bounds=[0]
    for c in text:bounds.append(bounds[-1]+len(c.encode('utf-8')))
    assert bounds[-1]==len(blob)
    spans=_lexical(text,stop);lex_bytes=[(bounds[a],bounds[b],s,k,r) for a,b,s,k,r in spans]
    # Byte-level ownership; ordinary whitespace may be attached to a word
    # token but punctuation outside its span cannot be silently retained.
    byte_owner=[None]*len(blob);white=[False]*len(blob)
    for j,c in enumerate(text):
        if c.isspace():white[bounds[j]:bounds[j+1]]=[True]*(bounds[j+1]-bounds[j])
    for j,(a,b,_,_,_) in enumerate(lex_bytes):byte_owner[a:b]=[j]*(b-a)
    members=[[] for _ in lex_bytes];pieces=[];selected=[]
    for i,((a,b),token,payload) in enumerate(zip(offsets,ids,raw,strict=True)):
        owners={v for v in byte_owner[a:b] if v is not None}
        if len(owners)>1:raise ValueError('indivisible BPE token crosses lexical spans')
        owner=next(iter(owners)) if owners else None
        if owner is not None and any(byte_owner[k] is None and not white[k] for k in range(a,b)):
            raise ValueError('indivisible BPE token crosses lexical and outer punctuation')
        keep=owner is not None and lex_bytes[owner][4]
        if owner is not None:members[owner].append(i)
        pieces.append(TokenPiece(i,int(token),a,b,payload,owner,keep))
        if keep:selected.append(i)
    lexemes=tuple(Lexeme(i,a,b,s,k,r,tuple(members[i])) for i,(a,b,s,k,r) in enumerate(lex_bytes))
    if any(not x.token_indices for x in lexemes):raise RuntimeError('uncovered lexical span')
    out=SpanPlan(VERSION,tokenizer_sha,pd,text,sha256(blob).hexdigest(),tuple(pieces),lexemes,tuple(int(ids[i]) for i in selected),tuple(selected))
    if out.original_bytes()!=blob or out.original_ids()!=ids:raise RuntimeError('byte/ID coverage violation')
    # Selected IDs themselves must be a complete UTF8 stream: every byte of
    # each retained lexical span is kept, so split multibyte characters cannot
    # become orphaned as a side effect of filtering.
    try:out.selected_bytes().decode('utf-8',errors='strict')
    except UnicodeDecodeError as e:raise ValueError('selected stream breaks UTF-8') from e
    return out


class LexicalTokenizer:
    """Immutable process-local tokenizer/policy contract for repeated reads.

    Capture actual full vocabulary, byte alphabet, and immutable merge/vocab
    asset receipt. Upstream tokenizer must separately attest its actual IDs;
    expected_bytes pins the canonical input stream. This is not a signature.
    """
    __slots__=('_raw','_decoder','_stop','tokenizer_sha','policy_sha','_sealed')
    def __init__(self,id_to_raw,byte_decoder,stop_words,*,asset_sha):
        from types import MappingProxyType
        raw=dict(id_to_raw);decoder=dict(byte_decoder);stop=frozenset(stop_words)
        if not isinstance(asset_sha,(tuple,list)) or len(asset_sha)!=2 or any(not isinstance(s,str) or len(s)!=64 or any(c not in '0123456789abcdef' for c in s) for s in asset_sha):raise ValueError('pinned vocabulary and merge asset hashes required')
        asset_sha=tuple(asset_sha)
        pin=tokenizer_digest(raw,decoder,asset_sha=asset_sha);pd=policy_digest(stop)
        object.__setattr__(self,'_raw',MappingProxyType(raw));object.__setattr__(self,'_decoder',MappingProxyType(decoder));object.__setattr__(self,'_stop',stop);object.__setattr__(self,'tokenizer_sha',pin);object.__setattr__(self,'policy_sha',pd);object.__setattr__(self,'_sealed',True)
    def __setattr__(self,name,value):raise AttributeError('immutable lexical tokenizer contract')
    def plan(self,token_ids,*,expected_bytes=None,expected_tokenizer_sha=None):
        if expected_tokenizer_sha is not None and expected_tokenizer_sha!=self.tokenizer_sha:raise ValueError('tokenizer generation mismatch')
        return plan_spans(token_ids,self._raw,self._decoder,self._stop,tokenizer_sha=self.tokenizer_sha,expected_bytes=expected_bytes)
