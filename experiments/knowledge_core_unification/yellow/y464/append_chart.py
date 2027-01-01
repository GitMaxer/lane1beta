"""Append-only typed source address chart in fixed source/context subspaces.
No native writes, no answer, no source value used as lexical code. Exact HKB
current owner/source evidence requalification on append or generation refresh.
"""
from dataclasses import dataclass,field
from hashlib import sha256
import math,json
import numpy as np
import torch
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y452.lexical_spans import LexicalTokenizer
from experiments.knowledge_core_unification.hkb.superposition import Memory,_probe
from experiments.knowledge_core_unification.hkb.joint import factual
from experiments.knowledge_core_unification.hkb.contract import encode
from ziwago.cognition.language.query_preparation import _ordered_bind
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.core.sdr import CompositionalVSABPEEncoder

VERSION='yellow.append-source-chart.v1'


def _hash(obj):return sha256(json.dumps(obj,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()).hexdigest()

def _bytes(x):return np.asarray(x,dtype='<f8').tobytes(order='C')


def _address(key):
    if type(key) is not tuple or len(key)!=7 or any(not isinstance(key[i],str) or not key[i] or len(key[i])>256 or key[i]!=key[i].strip() for i in (0,1,3,4,5,6)) or type(key[2]) is not int or not 0<=key[2]<2**53:raise ValueError('exact directed typed HKB address required')
    return key


@dataclass(frozen=True)
class Partition:
    source_dim:int=32
    seed:int=46401
    @property
    def basis(self):
        if type(self.source_dim) is not int or not 1<=self.source_dim<=63 or type(self.seed) is not int or not 0<=self.seed<2**32:raise ValueError('fixed 64D partition parameters')
        # Every element exactly representable +/-1/8; deterministic random
        # column permutation/signs fixed before any source or outcome.
        H=np.ones((1,1),dtype='<f8')
        while len(H)<64:H=np.block([[H,H],[H,-H]])
        rng=np.random.default_rng(self.seed);perm=rng.permutation(64);sign=rng.choice([-1.,1.],64)
        H=H[:,perm]*sign/8.;H.setflags(write=False);return H
    @property
    def digest(self):return sha256(_bytes(self.basis)+str((VERSION,self.source_dim,self.seed)).encode()).hexdigest()
    @property
    def source(self):return self.basis[:,:self.source_dim]
    @property
    def context(self):return self.basis[:,self.source_dim:]
    def project_context(self,x):
        a=np.asarray(x,dtype='f8');B=self.context
        if a.shape!=(64,) or not np.isfinite(a).all():raise ValueError('finite actual 64D context')
        return B@(B.T@a)


def encoder_pin(core):
    e=core.vsa_encoder
    if type(e) is not CompositionalVSABPEEncoder:raise ValueError('actual native VSA-BPE encoder required')
    # Pin all declared coefficient/address ingredients used by read-only
    # compilation. Vocabulary/merges independently bound by lexical contract.
    geometry=(e.n_base,e.n_sdr,e.n_modules,e.bins_per_module,e.active_per_module,e.d_out,e.vocab_size)
    return data_sha256((geometry,e.base_active_bins,e.module_offsets,e.w_proj,e.hashed_sdr.micro_weights,int(e.hashed_sdr.learn_updates),tuple(sorted(e.bpe_children.items()))))


def lexical_seed(core,lex,key):
    """Seven typed BPE factors, each independently ordered-bound, then bound.

    This is based on actual lexical tokens and repository native read-only VSA
    projections. Factor boundaries cannot collapse by text concatenation.
    Caller must independently justify the typed address; this isn't NLP parse.
    """
    _address(key)
    if type(lex) is not LexicalTokenizer:raise ValueError('immutable lexical contract')
    parts=[];tokens=[]
    for i,value in enumerate(key):
        text=str(value);ids=core.encode_text(text);plan=lex.plan(ids,expected_bytes=(' '+text.strip()).encode(),expected_tokenizer_sha=lex.tokenizer_sha)
        if not ids:raise ValueError('empty typed lexical factor')
        if i==5 and (len(plan.lexemes)!=1 or plan.lexemes[0].text!=text or not plan.lexemes[0].retained):raise ValueError('exact retained source identity lexical span required')
        # Preserve *all* actual tokens of typed metadata. Source identity is
        # checked by lexical span; short role/context/time fields remain real IDs.
        table=core.vsa_encoder.compile_cortical_table(ids,batched_projection=False).detach().cpu().double().numpy()
        parts.append(_ordered_bind(table));tokens.append(tuple(map(int,ids)))
    code=_ordered_bind(np.stack(parts));pin=sha256(_bytes(code)+_hash(tokens).encode()).hexdigest()
    return code,tuple(tokens),pin


def _stable(q):
    return (q.owner,q.address,q.width,q.binding_seed,q.pins,q.field_mask,q.packet.source_pin)


def _fact_sha(memory,key,q):
    f=factual(memory.owner,_probe(key))
    if f.evidence.status!='observed' or f.conflict_mask or tuple(f.evidence.pins)!=q.pins or f.paired.mask!=q.field_mask:raise ValueError('authoritative source evidence changed')
    return sha256(encode([q.address,f.evidence.pins,f.paired.mask,f.paired.rows])).hexdigest()


@dataclass(frozen=True)
class Entry:
    address:tuple
    lexical_tokens:tuple
    lexical_sha:str
    latent:bytes
    code64:bytes
    qualified:QualifiedPacket
    fact_sha:str
    recovery_drift:float=0.
    def vector(self):return np.frombuffer(self.code64,dtype='<f8')
    def latent_vector(self):return np.frombuffer(self.latent,dtype='<f8')


@dataclass(frozen=True)
class AppendChart:
    partition:Partition
    alpha:float
    relative_floor:float
    tokenizer_sha:str
    policy_sha:str
    geometry_sha:str
    owner:str
    generation:str
    epoch:int
    entries:tuple[Entry,...]
    map_sha:str
    owner_instance:int
    owner_ref:object=field(repr=False,compare=False)

    def digest(self):
        e=[(r.address,r.lexical_tokens,r.lexical_sha,sha256(r.latent).hexdigest(),sha256(r.code64).hexdigest(),_stable(r.qualified),r.qualified.packet.h_sha,r.qualified.generation,r.qualified.epoch,r.fact_sha,r.recovery_drift) for r in self.entries]
        return _hash([VERSION,self.partition.digest,self.alpha,self.relative_floor,self.tokenizer_sha,self.policy_sha,self.geometry_sha,self.owner,self.generation,self.epoch,e])

    def entry(self,key):
        matches=[e for e in self.entries if e.address==key]
        if len(matches)!=1:raise ValueError('unknown/unregistered typed source address')
        return matches[0]


def _make(partition,alpha,relative_floor,lex,geometry,memory,entries):
    from dataclasses import replace
    chart=AppendChart(partition,alpha,relative_floor,lex.tokenizer_sha,lex.policy_sha,geometry,memory.owner._owner.namespace,memory.generation,memory.epoch,tuple(entries),'',id(memory.owner),memory.owner)
    return replace(chart,map_sha=chart.digest())


def _memory(memory):
    if type(memory) is not Memory or not memory.current() or not memory.content_current():raise ValueError('actual current intact HKB generation required')


def start(core,lex,memory,*,partition=Partition(),alpha=2**-.5,relative_floor=1.e-8):
    _memory(memory)
    if type(lex) is not LexicalTokenizer or type(partition) is not Partition or isinstance(alpha,bool) or not isinstance(alpha,(float,int)) or not math.isfinite(alpha) or not 0<alpha<1:raise ValueError('explicit fixed chart geometry')
    if not isinstance(relative_floor,(float,int)) or isinstance(relative_floor,bool) or not 1.e-12<=relative_floor<=1.e-3:raise ValueError('fixed degeneracy floor')
    _=partition.basis;return _make(partition,float(alpha),float(relative_floor),lex,encoder_pin(core),memory,())


def _verify_structure(chart,core,lex,memory):
    if type(chart) is not AppendChart or type(lex) is not LexicalTokenizer or type(memory) is not Memory or chart.owner_ref is not memory.owner or chart.owner_instance!=id(memory.owner) or chart.owner!=memory.owner._owner.namespace:raise ValueError('wrong live HKB owner instance')
    if type(chart.partition) is not Partition or not 0<chart.alpha<1 or not 1.e-12<=chart.relative_floor<=1.e-3:raise ValueError('invalid fixed partition parameters')
    if chart.map_sha!=chart.digest() or chart.tokenizer_sha!=lex.tokenizer_sha or chart.policy_sha!=lex.policy_sha or chart.geometry_sha!=encoder_pin(core):raise ValueError('changed chart/tokenizer/policy/encoder geometry')
    if len(chart.entries)>chart.partition.source_dim or len({e.address for e in chart.entries})!=len(chart.entries):raise ValueError('chart capacity/identity')
    if chart.entries:
        B=chart.partition.source;U=np.stack([r.latent_vector() for r in chart.entries],axis=1);V=np.stack([r.vector() for r in chart.entries],axis=1)
        if U.shape!=(chart.partition.source_dim,len(chart.entries)) or V.shape!=(64,len(chart.entries)) or not np.isfinite(U).all() or not np.isfinite(V).all() or np.max(abs(U.T@U-np.eye(len(chart.entries))))>1.e-10 or np.max(abs(V.T@V-np.eye(len(chart.entries))))>1.e-10 or np.max(abs(B@U-V))>1.e-12:raise ValueError('invalid fixed subspace or orthogonality')
        if any(e.qualified.address!=e.address or e.qualified.generation!=chart.generation or e.qualified.epoch!=chart.epoch for e in chart.entries):raise ValueError('entry receipt generation mismatch')


def requalify(chart,core,lex,memory):
    """Refresh generation only if every prior factual address is unchanged.

    No old lexical vector or code recalculation, no revision or source
    replacement. Current actual Q packet must have exact stable evidence.
    """
    _memory(memory);_verify_structure(chart,core,lex,memory)
    if memory.epoch<chart.epoch:raise ValueError('older memory epoch')
    entries=[]
    from dataclasses import replace
    for e in chart.entries:
        q=QualifiedPacket.issue(memory,e.address)
        if _stable(q)!=_stable(e.qualified) or _fact_sha(memory,e.address,q)!=e.fact_sha:raise ValueError('prior source revised, revoked, reinterpreted or changed support')
        # Y427 validates each recovered field against its authoritative source
        # (<1e-8). Repacking can shift FP64 recovery bytes without changing
        # exact factual rows. Triangle-bound the recovered drift separately.
        drift=float(np.max(abs(q.packet.h()-e.qualified.packet.h())))
        if drift>2.1e-8:raise ValueError('old recovered representation drift exceeds qualification bound')
        entries.append(replace(e,qualified=q,recovery_drift=drift))
    if memory.generation==chart.generation and memory.epoch==chart.epoch:return chart
    return _make(chart.partition,chart.alpha,chart.relative_floor,lex,chart.geometry_sha,memory,entries)


def append(chart,core,lex,memory,key,*,relative_floor=None):
    """Atomic chart successor; unchanged old entry bytes and fixed complement.

    Actual current source is independently recovered. Orthogonalize only the
    new projected lexical code within the reserved source space, no polar
    refit, random fallback or older code rotation.
    """
    key=_address(key)
    if relative_floor is not None and (isinstance(relative_floor,bool) or not isinstance(relative_floor,(float,int)) or float(relative_floor)!=chart.relative_floor):raise ValueError('cannot change declared degeneracy floor on append')
    c=requalify(chart,core,lex,memory)
    if any(e.address==key for e in c.entries):return c
    if len(c.entries)>=c.partition.source_dim:raise ValueError('reserved source subspace capacity exhausted')
    q=QualifiedPacket.issue(memory,key);raw,tokens,lexsha=lexical_seed(core,lex,key);B=c.partition.source;v=B.T@raw;projected_norm=float(np.linalg.norm(v));r=v.copy()
    # Two-pass modified Gram-Schmidt on existing immutable latent code bytes.
    # No operation touches old columns or the context basis.
    for _ in range(2):
        for entry in c.entries:
            u=entry.latent_vector();r-=float(u@r)*u
    norm=float(np.linalg.norm(r))
    if not math.isfinite(norm) or norm<=c.relative_floor*max(projected_norm,1.):raise ValueError('source lexical residual rank degeneracy')
    u=r/norm;code=B@u
    entry=Entry(key,tokens,lexsha,_bytes(u),_bytes(code),q,_fact_sha(memory,key,q));out=_make(c.partition,c.alpha,c.relative_floor,lex,c.geometry_sha,memory,c.entries+(entry,))
    _verify_structure(out,core,lex,memory);q.validate(memory)
    # Exact old bytes, no chart rotation and no context projection change.
    if any((a.latent,a.code64)!=(b.latent,b.code64) for a,b in zip(chart.entries,out.entries)) or chart.partition.digest!=out.partition.digest:raise RuntimeError('old chart changed during append')
    return out


def transmit(chart,core,lex,memory,prompt,key,pole):
    """Require exact typed route plus a unique literal source lexical span.

    The typed key is external independently validated admission; this method
    does not infer context/relation from text or convert ambiguous keys into
    knowledge. Unknown/unobserved/revoked or stale generation fail closed.
    """
    _memory(memory);_verify_structure(chart,core,lex,memory)
    if chart.generation!=memory.generation or chart.epoch!=memory.epoch:raise ValueError('stale chart: explicit requalification required')
    key=_address(key);e=chart.entry(key);q=QualifiedPacket.issue(memory,key)
    if q!=e.qualified or _fact_sha(memory,key,q)!=e.fact_sha:raise ValueError('current exact source receipt mismatch')
    plan=lex.plan(core.encode_text(prompt),expected_bytes=(' '+prompt.strip()).encode(),expected_tokenizer_sha=chart.tokenizer_sha)
    names={r.address[5] for r in chart.entries};matches=[s for s in plan.lexemes if s.text in names]
    if len(matches)!=1 or matches[0].text!=key[5]:raise ValueError('unknown, mismatched or ambiguous literal source span')
    x=np.asarray(pole)
    if x.shape!=(64,) or x.dtype not in (np.float32,np.float64) or not np.isfinite(x).all():raise ValueError('actual finite FP32/64 context pole')
    ctx=chart.partition.project_context(x);norm=float(np.linalg.norm(ctx))
    if not math.isfinite(norm) or norm<=1.e-8:raise ValueError('no independent fixed context complement')
    y=(math.sqrt(1-chart.alpha**2)*(ctx/norm)+chart.alpha*e.vector()).astype(x.dtype);B=chart.partition.source
    expected=chart.alpha*e.latent_vector();actual=B.T@y.astype('f8')
    if np.max(abs(expected-actual))>1.e-6:raise ValueError('represented source geometry drift')
    return y,dict(status='source_chart',address=key,source_pin=q.packet.source_pin,lexical_sha=e.lexical_sha,source_span_ids=tuple(plan.pieces[i].token_id for i in matches[0].token_indices),map_sha=chart.map_sha,partition_sha=chart.partition.digest,alpha=chart.alpha,context_sha=sha256(_bytes(ctx)).hexdigest())
