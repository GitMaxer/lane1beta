"""Detached typed source preservation planning: HMCE2 scope+BPE and Blue G8.

HMCE1 typed atlas reads remain separate; this plan grants no factual authority.
No native hooks, token fabrication, teacher labels, or CA3/SLL updates.
"""
from dataclasses import dataclass
from pathlib import Path
import asyncio,hashlib,os,threading
import compiler,scope_bpe,span_scope,typed_filter,identity_binding as ib,typed_geometry as tg, classifier, vendor_hmce_typed_atlas as donor

PINS={
 'compiler.py':'2dc43c0c702dcf72232a6f1b808268be73f9bbf493ebd72444ee5942f172fdc5',
 'scope_bpe.py':'6239cb37fdf0008296228fc6c524c2839c1ffbf31f0b6ff80cc6763e8803ff53',
 'span_scope.py':'8b2a4a5989b64ea1947efca46d708428e28462c3563261952b894384900c17d3',
 'typed_filter.py':'92758358efc79c60513edddd4d5603d56f4e9cf3bfbf456b64041a5bc7faeb2c',
 'identity_binding.py':'2394343b7e1fbaafeae613a9d837094f36d815f00d7452a0d33ed0913223f785',
 'typed_geometry.py':'ca2a99f66847c1429af6506b7c6c28c50e24b8e0f727b00e4cf5134997548e3c',
 'classifier.py':'ef17ccc13b3cafbf63e9816746f8eeed34bf04ddcd9aac8247e3f42632f4dfd7',
 'vendor_hmce_typed_atlas.py':'19b54cf735a36c3ed265e7ee946a9e3a1d06731fa476d5765e7afd88e5687e13',
}

def require(c,m):
    if not c:raise ValueError(m)
def _task():
    try:return asyncio.current_task()
    except RuntimeError:return None

def _check_sources():
    for mod in (compiler,scope_bpe,span_scope,typed_filter,ib,tg,classifier,donor):
        p=Path(mod.__file__);require(PINS[p.name]==hashlib.sha256(p.read_bytes()).hexdigest(),'exact experimental source pin')

@dataclass(frozen=True)
class Literal:
    kind:str
    start:int
    end:int
    raw:bytes
    scope_status:str
    token_ordinals:tuple[int,...]

@dataclass(frozen=True)
class Plan:
    source_sha:str
    source_claim_sha:str
    identity_digest:str
    observation_sha:str
    scope_pin:str
    scope_status:str
    raw_scope_status:str
    scope_method:str
    scope_masked_sha:str|None
    opaque_atom:tuple[int,int]|None
    variant:str
    mode:str
    dose_status:str
    literal_spans:tuple[Literal,...]
    actual_ids:tuple[int,...]
    stock_sites:tuple[int,...]
    protected_sites:tuple[int,...]
    chosen_sites:tuple[int,...]
    chosen_ids:tuple[int,...]
    added_sites:tuple[int,...]
    authority:bool=False
    execution_permitted:bool=False

class TypedIngress:
    def __init__(self,binding,scope,bpe):
        _check_sources();require(type(binding)is ib.IdentityBinding and type(scope)is span_scope.ScopeAtlas and type(bpe)is compiler.BPE,'exact source/lexical scope/tokenizer owner types')
        self.binding,self.scope,self.bpe=binding,scope,bpe
        self._owner=(os.getpid(),threading.current_thread(),_task());self._closed=False
    def _live(self):require(not self._closed and self._owner==(os.getpid(),threading.current_thread(),_task()),'closed or foreign ingress scope')
    def close(self):self._live();self._closed=True
    @staticmethod
    def _scope_status(span,scoped):
        if scoped['status']!='candidate':return 'unknown_scope'
        a,b=span.start,span.end;all_spans=scoped['spans']
        # A lexical item overlapping any nonassertive content is withheld,
        # never converted into negative evidence. Physical literal still preserved.
        if any(s['kind']!='asserted' and a<s['content_end'] and b>s['content_start'] for s in all_spans):return 'scope_withheld'
        containers=[s for s in all_spans if s['content_start']<=a and b<=s['content_end']]
        if not containers:return 'unknown_scope'
        inner=min(containers,key=lambda s:s['content_end']-s['content_start'])
        if any(s['parent_start']==inner['scope_start'] for s in all_spans):return 'nested_unresolved'
        return 'asserted_candidate_only' if inner['kind']=='asserted' else 'scope_withheld'
    def _opaque_scope(self,obs,pieces):
        """Explicit atom-aware scope *proposal*; original BPE/source never masked.

        Donor's grammar regards unmatched ']' as a closer, including exact explicit
        entity[...] name[...] syntax. Treat only the CURRENT witnessed occurrence
        as an opaque literal atom. Masking is exclusively internal to scope scan,
        preserves byte offsets, cannot create a trained marker, refuses any
        marker crossing the atom boundary. No classifier, factual, or execution
        authority. Preserve raw donor scope status separately for controls.
        """
        raw=obs.raw;matches=[m for m in ib.PATTERN.finditer(raw) if (m.start(2),m.end(2))==(obs.identity.start,obs.identity.end)]
        require(len(matches)==1,'exact current explicit claim atom')
        a,b=matches[0].span();atom=(a,b)
        markers=set(self.scope.openmap)|{p[1] for p in self.scope.patterns}|set(self.scope.conflicts)
        require(len(markers)<=8192 and all(type(m)is bytes and 0<len(m)<=64 for m in markers),'bounded exact scope markers')
        def refused(reason):return dict(status=reason,spans=(),scope_pin=self.scope.pin),None,atom
        if b'\0' in raw or any(b'\0' in m for m in markers):return refused('unknown_mask_symbol')
        for marker in markers:
            i=raw.find(marker)
            while i!=-1:
                end=i+len(marker)
                if i<b and end>a and not(a<=i and end<=b):return refused('unknown_crossing_marker')
                i=raw.find(marker,i+1)
        masked=raw[:a]+b'\0'*(b-a)+raw[b:];r=self.scope.compile(masked)
        starts=[];n=0
        for i,piece in enumerate(pieces):starts.append((n,n+len(piece),i));n+=len(piece)
        whole=b' '+raw;out=[]
        for v in r['spans']:
            # Boundaries should never cut through the exact opaque atom.
            require(not any(a<x<b for x in (v.start,v.content_start,v.content_end,v.end)),'opaque scope marker crossing')
            lo,hi=v.content_start+1,v.content_end+1
            hits=tuple((max(lo,i),min(hi,j),k)for i,j,k in starts if i<hi and j>lo)
            require(bool(hits) and b''.join(whole[i:j]for i,j,k in hits)==raw[v.content_start:v.content_end],'actual unmasked BPE scope coverage')
            out.append(dict(kind=v.kind,scope_start=v.start,scope_end=v.end,content_start=v.content_start,content_end=v.content_end,parent_start=v.parent_start,token_intersections=hits))
        return dict(status=r['status'],spans=tuple(out),scope_pin=self.scope.pin),hashlib.sha256(masked).hexdigest(),atom
    def plan(self,obs,pin,actual_ids,stock_ids,*,variant='identity_quantity',mode='stock'):
        self._live();require(type(variant)is str and type(mode)is str and variant in ('identity_quantity','typed_literal_scope','typed_literal_scope_atom') and mode in ('stock','preserve','sham'),'explicit research control')
        require(type(obs)is tg.Observation and type(actual_ids)is tuple and type(stock_ids)is tuple and len(actual_ids)<=1024 and len(stock_ids)<=len(actual_ids) and all(type(t)is int and 0<=t<50257 for t in actual_ids+stock_ids),'bounded actual source input')
        # Never substitute lexical candidate similarity for the actual current opaque source claim.
        resolved=self.binding.explicit(obs,pin);require(resolved.status=='source_claim' and resolved.pin_sha==pin.claim_sha,'current explicit identity source only')
        # HMCE2 verifies actual IDs against exact official BPE bytes and scope span intersections.
        raw_scope=scope_bpe.bind_scope(self.scope,obs.raw,self.bpe,actual_ids)
        scoped=raw_scope;scope_method='stock_scope';masked_sha=None;atom=None
        pieces=tuple(bytes(self.bpe.mod._GPT2_BYTE_DECODER[c]for c in self.bpe.inv[t])for t in actual_ids)
        if variant=='typed_literal_scope_atom':
            scoped,masked_sha,atom=self._opaque_scope(obs,pieces);scope_method='current_explicit_literal_atom_proposal'
        spans=[('identity',obs.identity)]+[(f'A:{f.axis}',f.span)for f in obs.a]
        if variant in ('typed_literal_scope','typed_literal_scope_atom'):
            spans += [(f'B:{f.axis}',f.span)for f in obs.b]
            if obs.role is not None:spans.append(('role_literal',obs.role))
            spans += [('context_literal',s)for s in obs.context]+[('path_literal',s)for s in obs.path]
        spans=list(dict.fromkeys(spans));require(len(spans)<=128,'typed span bound')
        # Recognized scope delimiters are observed raw control bytes, not inferred factual categories.
        markers=[]
        if variant in ('typed_literal_scope','typed_literal_scope_atom') and scoped['status']=='candidate':
            for s in scoped['spans']:
                markers.extend((('scope_delimiter',tg.Span(s['scope_start'],s['content_start'])),('scope_delimiter',tg.Span(s['content_end'],s['scope_end']))))
        spans+=markers;require(len(spans)<=192,'typed and scope literal bound')
        raw_bounds=[];at=0
        for piece in pieces:raw_bounds.append((at,at+len(piece)));at+=len(piece)
        rows=[]
        for kind,s in spans:
            # Exact UTF-8 endpoints and intersections; source fields themselves
            # have already been validated by the donor Observation/Binding.
            literal=s.text(obs.raw).encode('utf-8');ords=tuple(i for i,(l,r) in enumerate(raw_bounds) if l<s.end+1 and r>s.start+1)
            require(bool(ords) and b''.join((b' '+obs.raw)[max(s.start+1,raw_bounds[i][0]):min(s.end+1,raw_bounds[i][1])]for i in ords)==literal,'exact literal coverage')
            state='lexical_scope_marker' if kind=='scope_delimiter' else self._scope_status(s,scoped)
            rows.append(Literal(kind,s.start,s.end,literal,state,ords))
        # Blue G8's actual donor budget/control chooses only existing input sites.
        source=typed_filter.source_witness(obs.raw,actual_ids,pieces,tuple((s.start,s.end)for s in rows))
        chosen,receipt=typed_filter.choose(source,stock_ids,mode)
        require(tuple(source.protected)==tuple(sorted({i for s in rows for i in s.token_ordinals})),'exact union of protected positions')
        require(tuple(chosen)==tuple(actual_ids[i]for i in receipt['actual_sites']),'actual source site IDs')
        return Plan(hashlib.sha256(obs.raw).hexdigest(),resolved.pin_sha,resolved.authorized_digest,obs.receipt_sha(),scoped['scope_pin'],scoped['status'],raw_scope['status'],scope_method,masked_sha,atom,variant,mode,receipt['status'],tuple(rows),actual_ids,tuple(receipt['stock_sites']),source.protected,tuple(receipt['actual_sites']),tuple(chosen),tuple(receipt['added_sites']))
    def current(self,plan,obs,pin,actual_ids,stock_ids):
        try:return type(plan)is Plan and not plan.authority and not plan.execution_permitted and plan==self.plan(obs,pin,actual_ids,stock_ids,variant=plan.variant,mode=plan.mode)
        except (ValueError,TypeError,KeyError,RuntimeError):return False
