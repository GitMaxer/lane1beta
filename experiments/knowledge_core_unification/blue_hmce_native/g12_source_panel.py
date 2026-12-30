"""Prospective G12 hidden A/B facet source panel; literal parser no teacher.

Route = ordered observed refs, literal query role, literal question facet.
Templates share route, context is intentionally nuisance on this fixture.
Teacher is separate, arbitrary known-ref codebook; not in route/adapter.
"""
from dataclasses import dataclass
import collections,hashlib,re
import numpy as np
from source_panel import Source

ENTITIES=(('Martha','R20',3,'metal','smooth'),('Peter','R22',6,'cloth','rough'),('Clara','R24',7,'wood','rough'),('Oscar','R26',9,'stone','smooth'),('Diana','R28',5,'metal','rough'),('Felix','R30',8,'wood','smooth'))
TRAIN_PAIRS=((0,1),(2,3)); NEW_PAIRS=((0,2),(1,3)); UNKNOWN_PAIRS=((4,5),)
FACETS={'A':'color','B':'symbol'};ROLES=('sender','recipient')

@dataclass(frozen=True)
class Record:
    refs:tuple[str,str]
    names:tuple[str,str]
    role:str
    facet:str
    template:int

def req(v,m):
    if not v:raise RuntimeError(m)
def ent(pre):return rb'(?P<%sname>[A-Z][a-z]+) ref (?P<%sref>R[0-9]{2}) mass (?P<%smass>[1-9][0-9]?) tags (?P<%skind>[a-z]+) (?P<%stexture>[a-z]+)'%((pre,)*5)
S,R=ent(b's'),ent(b'r');Q=rb'\. Report the (?P<role>sender|recipient) badge (?P<facet>color|symbol)\.'
PATTERNS=(re.compile(rb'Dawn file: '+S+rb' sent a parcel to '+R+Q),re.compile(rb'Noon file: '+R+rb' received a parcel from '+S+Q),re.compile(rb'Night file: parcel from '+S+rb' reached '+R+Q))
def parse(raw):
    if type(raw)is not bytes:return None
    for t,p in enumerate(PATTERNS):
        m=p.fullmatch(raw)
        if m is None:continue
        refs=tuple(m.group(x+'ref').decode()for x in ('s','r'));names=tuple(m.group(x+'name').decode()for x in ('s','r'))
        if refs[0]==refs[1]or names[0]==names[1]:return None
        return Record(refs,names,m.group('role').decode(),m.group('facet').decode(),t)
    return None

def key(s):
    f=parse(s.raw);return None if f is None else(f.refs,f.role,f.facet)

def _lit(i):
    name,ref,m,k,t=ENTITIES[i];return f'{name} ref {ref} mass {m} tags {k} {t}'
def source(phase,category,i,pair,orientation,role,template):
    x,y=pair if orientation==0 else pair[::-1];a,b=_lit(x),_lit(y)
    body=(f'Dawn file: {a} sent a parcel to {b}',f'Noon file: {b} received a parcel from {a}',f'Night file: parcel from {a} reached {b}')[template]
    raw=f'{body}. Report the {role} badge {FACETS[phase]}.'.encode();f=parse(raw);req(f is not None and f.template==template and f.facet==FACETS[phase],'exact literal G12 source')
    return Source(f'g12-{phase}-{category}-{i}-{orientation}-{role}-{template}',0,raw,'train'if category=='train'else'heldout',phase,template)

def inventory(phase):
    req(phase in FACETS,'declared facet');out=[]
    for category,pairs,templates in (('train',TRAIN_PAIRS,(0,1)),('known_paraphrase',TRAIN_PAIRS,(2,)),('new_partner',NEW_PAIRS,(2,)),('unknown_ref',UNKNOWN_PAIRS,(2,))):
        for i,pair in enumerate(pairs):
            for orientation in (0,1):
                for role in ROLES:
                    for template in templates:out.append(source(phase,category,i,pair,orientation,role,template))
    req(len(out)==36 and len({s.raw for s in out})==len(out),'exact source cohort')
    return tuple(out)

def category(s):return s.source_id.split('-')[2]

def teacher(s):
    """Supervised response only; NEVER called by key/admission/schedule."""
    f=parse(s.raw);req(f is not None,'teacher source grammar')
    ref=f.refs[ROLES.index(f.role)]
    refs=[x[1]for x in ENTITIES[:4]]
    if ref not in refs:return None
    # Hidden arbitrary supervised labels, absent from both observed participants.
    codes=('amber','pink','silver','gold')if f.facet=='color'else('circle','square','star','triangle')
    target=codes[refs.index(ref)];req(target.encode()not in s.raw,'hidden output absent from literal sensor source');return target

def deranged_routes(sources,seed=3571):
    """Source-deranged mapping with exact cardinality, not a pure key rename.

    Per facet, each of8 true keys gets one member from template0 and one
    from independently deranged template1, never same true pair. Held
    known paraphrase maps to a third distinct route. Unseen true routes
    get None (stock fallback, no write). No response or teacher data.
    """
    out={};g=np.random.default_rng(seed)
    for phase in FACETS:
        ss=[s for s in sources if s.phase==phase];tr=[s for s in ss if s.split=='train'];keys=sorted({key(s)for s in tr});req(len(keys)==8 and collections.Counter(key(s)for s in tr)=={k:2 for k in keys},'balanced true route groups')
        order=[keys[int(i)]for i in g.permutation(len(keys))];p0={k:order[(i+1)%len(order)]for i,k in enumerate(order)};p1={k:order[(i+2)%len(order)]for i,k in enumerate(order)};p2={k:order[(i+3)%len(order)]for i,k in enumerate(order)}
        for s in ss:
            k=key(s);out[s.source_id]=(p0,p1,p2)[s.template].get(k)
        req(collections.Counter(out[s.source_id]for s in tr)=={k:2 for k in keys},'exact sham route cardinality')
        req(all(len({k,p0[k],p1[k],p2[k]})==4 for k in keys),'true source role/facet keys fully deranged and template pairs split')
    return out

def schedule(rows,wave):
    train=[x for x in rows if x['split']=='train'];req(len(train)==16 and 1<=wave<=6,'fixed native source dose')
    out=[train[(i+3*wave+5*j)%16]for j in range(2)for i in range(16)];req(all(sum(y['key']==x['key']for y in out)==2 for x in train),'exact per-source balanced schedule');return out
