"""G12N finite source grammar and exact source-only raw/BPE witnesses.
No teacher labels, badge maps or output IDs are imported here.
"""
from dataclasses import dataclass
import re,hashlib
from source_panel import Source

SEED=4331
NAMES=('Grace','Victor','Nora','Derek');UNKNOWN=('Paula','Ruth');ROLES=('sender','recipient');FACETS={'A':'color','B':'symbol'}
CONTEXTS=(
 'a quiet valley beneath snowy mountains near pine branches',
 'a crowded harbor beyond fishing boats alongside weather reports',
 'a bright museum beside ancient paintings behind plaster statues',
 'a windy stadium under running tracks overlooking cheering crowds',
 'a deep forest surrounded by mossy rocks bordering flowing streams',
 'a distant desert between sandy dunes past scattered ruins',
)
TEMPLATES=(
 'Survey at {ctx}: {sender} sent a parcel to {recipient}. Give the {asked} badge {facet}.',
 'Dispatch near {ctx}: {recipient} received a parcel from {sender}. Identify the {asked} badge {facet}.',
 'Record inside {ctx}: {sender} delivered a parcel to {recipient}. Report the {asked} badge {facet}.',
 'Witness around {ctx}: {recipient} accepted a parcel sent by {sender}. State the {asked} badge {facet}.',
 'Log across {ctx}: a parcel from {sender} reached {recipient}. Tell the {asked} badge {facet}.',
 'Note beyond {ctx}: {recipient} collected a parcel from {sender}. Name the {asked} badge {facet}.',
)
SPLITS=('fit','fit','cal','cal','held','held')
PAIRINGS={'fit':((0,1),(2,3)),'cal':((0,2),(1,3)),'held':((0,3),(1,2))}
S=rb'(?P<sender>[A-Z][a-z]{1,15})';R=rb'(?P<recipient>[A-Z][a-z]{1,15})';Q=rb'(?P<asked>sender|recipient) badge (?P<facet>color|symbol)\.'
CTX=lambda i:rb'(?P<context>'+re.escape(CONTEXTS[i].encode())+rb')'
PATTERNS=(
 re.compile(rb'Survey at '+CTX(0)+rb': '+S+rb' (?P<sender_mark>sent) a parcel (?P<recipient_mark>to) '+R+rb'\. Give the '+Q),
 re.compile(rb'Dispatch near '+CTX(1)+rb': '+R+rb' (?P<recipient_mark>received) a parcel (?P<sender_mark>from) '+S+rb'\. Identify the '+Q),
 re.compile(rb'Record inside '+CTX(2)+rb': '+S+rb' (?P<sender_mark>delivered) a parcel (?P<recipient_mark>to) '+R+rb'\. Report the '+Q),
 re.compile(rb'Witness around '+CTX(3)+rb': '+R+rb' (?P<recipient_mark>accepted) a parcel (?P<sender_mark>sent by) '+S+rb'\. State the '+Q),
 re.compile(rb'Log across '+CTX(4)+rb': a parcel (?P<sender_mark>from) '+S+rb' (?P<recipient_mark>reached) '+R+rb'\. Tell the '+Q),
 re.compile(rb'Note beyond '+CTX(5)+rb': '+R+rb' (?P<recipient_mark>collected) a parcel (?P<sender_mark>from) '+S+rb'\. Name the '+Q),
)

def req(v,m):
    if not v:raise RuntimeError(m)
@dataclass(frozen=True)
class Frame:
    raw:bytes
    template:int
    participants:tuple
    asked:str
    asked_span:tuple
    facet:str
    facet_span:tuple
    context_span:tuple
    @property
    def selected(self):return next(p for p in self.participants if p[0]==self.asked)
    @property
    def key(self):return ('observed_role_ref_facet',self.asked,self.selected[1],self.facet)

def parse(raw):
    if type(raw)is not bytes:return None
    for t,p in enumerate(PATTERNS):
        m=p.fullmatch(raw)
        if m is None:continue
        pp=tuple((role,m.group(role).decode(),m.span(role),m.span(role+'_mark'))for role in ROLES)
        if pp[0][1]==pp[1][1]:return None
        return Frame(raw,t,pp,m.group('asked').decode(),m.span('asked'),m.group('facet').decode(),m.span('facet'),m.span('context'))
    return None

def route(raw):
    f=parse(raw);return f.key if f is not None else None

def source_key(s):return route(s.raw)
def literal(raw):
    f=parse(raw);return None if f is None else(f.key,f.selected[2],f.template)

def source(phase,cohort,t,pair,orientation,asked):
    x,y=pair if orientation==0 else pair[::-1]
    raw=TEMPLATES[t].format(ctx=CONTEXTS[t],sender=x,recipient=y,asked=asked,facet=FACETS[phase]).encode();f=parse(raw);req(f is not None and f.template==t and f.facet==FACETS[phase],'exact source-only grammar')
    s=Source(f'G12N-{phase}-{cohort}-{t}-{x}-{y}-{asked}',0,raw,'train'if cohort in ('fit','cal')else'heldout'if cohort=='held'else'negative',phase,t)
    return s

def inventory(phase):
    req(phase in FACETS,'declared source facet');out=[]
    for t,cohort in enumerate(SPLITS):
        for i,j in PAIRINGS[cohort]:
            for orient in (0,1):
                for role in ROLES:out.append(source(phase,cohort,t,(NAMES[i],NAMES[j]),orient,role))
    # Four untrained selected-ref safety probes per facet, exact unseen names.
    for t in (4,5):
        for i,role in enumerate(ROLES):
            pair=(UNKNOWN[i],NAMES[(t+i)%4])if role=='sender'else(NAMES[(t+i)%4],UNKNOWN[i]);out.append(source(phase,'safety',t,pair,0,role))
    req(len(out)==52 and len({s.raw for s in out})==52 and len({s.source_id for s in out})==52,'exact independent raw source cohort')
    return tuple(out)

def cohort(s):return s.source_id.split('-')[2]

def witness_from_pieces(s,ids,pieces):
    req(len(ids)==len(pieces)and b''.join(pieces)==b' '+s.raw,'exact authorized public BPE source bytes');f=parse(s.raw);req(f is not None,'source literal grammar')
    offsets=[];p=0
    for i,b in enumerate(pieces):offsets.append((p,p+len(b),i,ids[i]));p+=len(b)
    def span(ab):
        a,b=ab;h=[(i,t)for x,y,i,t in offsets if x<b+1 and y>a+1];req(h,'actual literal source span BPE overlap')
        return dict(span=[a,b],literal=s.raw[a:b].decode(),sites=[i for i,t in h],ids=[t for i,t in h])
    return dict(raw_sha=s.digest,key=list(f.key),template=f.template,participants=[dict(role=r,reference=span(a),marker=span(b))for r,n,a,b in f.participants],query=span(f.asked_span),facet=span(f.facet_span),context=span(f.context_span),authority='source_only_literal_grammar_no_teacher')

def source_bpe(core,s):
    from ziwago.app.tokenizer import _GPT2_BYTE_DECODER
    ids=tuple(core.encode_text(s.prompt));pieces=[bytes(_GPT2_BYTE_DECODER[c]for c in core._id_to_token_raw[t])for t in ids];return ids,witness_from_pieces(s,ids,pieces)
