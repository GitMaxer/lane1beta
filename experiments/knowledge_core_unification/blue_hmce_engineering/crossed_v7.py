"""V7 corrected known-ref composition panel, exact byte witnesses, separate teacher provenance."""
from __future__ import annotations
from dataclasses import dataclass
from collections import Counter,defaultdict
from itertools import product
import re,hashlib
import numpy as np
from typed_geometry import Observation,Span,AField,BField,TypedAtlas64,canon,sha
from trajectory_v6 import SignedSketch,TrajectoryLayout

NAMES=('Clara','Oscar','Diana','Felix','Nora','Harry','Alice','David',
       'Emma','Robert','Lily','James','Lucy','Henry','Anna','Peter','Maya','Paul','Iris','John')
# Four independent ref-pair families per FIT and CAL; two disjoint families/window.
FIT_PAIRS=((0,1),(2,3),(4,5),(6,7))
CAL_PAIRS=((8,9),(10,11),(12,13),(14,15))
UNKNOWN_PAIRS=((16,17),(18,19))
TASKS=('identity','mass','kind','texture','badge')
STATES=tuple(product((0,1),repeat=3)) # mass, kind and texture are independently varied.
def _span(m,k):return Span(*m.span(k))
def _entity(p):
    p=p.encode()
    return rb'(?P<%s_name>[A-Z][a-z]{1,15}) ref (?P<%s_ref>R[0-9]{2}) mass (?P<%s_mass>[0-9]{1,2}) tags (?P<%s_kind>[a-z]{2,16}) (?P<%s_texture>[a-z]{2,16})'%((p,)*5)
_S,_R=_entity('s'),_entity('r')
_CTX=rb'(?P<context>Dawn|Night) file: '
_Q=rb'(?P<question>Who (?P<ask_a>sent|received) the parcel\?|Report the (?P<ask_b>sender|recipient) (?P<property>mass|kind|texture|badge color)\.)'
_PATTERNS=(
    re.compile(_CTX+_S+rb' (?P<s_role>sent) a parcel (?P<r_role>to) '+_R+rb'\. '+_Q),
    re.compile(_CTX+_R+rb' (?P<r_role>received) a parcel (?P<s_role>from) '+_S+rb'\. '+_Q),
    re.compile(_CTX+rb'parcel (?P<s_role>from) '+_S+rb' (?P<r_role>reached) '+_R+rb'\. '+_Q),
)
@dataclass(frozen=True)
class Participant:
    name:Span
    identity:Span
    measurement:Span
    kind:Span
    texture:Span
    role_marker:Span
    grammatical_role:str

@dataclass(frozen=True)
class Frame:
    raw:bytes
    participants:tuple[Participant,Participant]
    situation:Span
    question:Span
    query_marker:Span
    property_marker:Span|None
    template:int
    @property
    def path(self):
        return tuple(sorted((self.situation,self.query_marker,*(()if self.property_marker is None else(self.property_marker,)),
                              *[s for p in self.participants for s in(p.name,p.identity,p.role_marker)]),key=lambda s:s.start))
    @property
    def canonical(self):return tuple(sorted(self.participants,key=lambda p:p.identity.text(self.raw)))

@dataclass(frozen=True)
class Source:
    source_id:str
    revision:int
    raw:bytes
    split:str # fit/cal/heldout
    category:str # design metadata only
    window:int # source-group assignment only
    task:str
    @property
    def prompt(self):return self.raw.decode()
    @property
    def digest(self):return sha(self.raw)
    @property
    def phase(self):return 'A'if self.task=='identity'else'B'
    @property
    def template(self):
        f=parse(self.raw);return -1 if f is None else f.template

def parse(raw):
    if type(raw)is not bytes:raise TypeError('exact source bytes')
    if not 0<len(raw)<=4096:return None
    for template,p in enumerate(_PATTERNS):
        m=p.fullmatch(raw)
        if m is None:continue
        def entity(prefix,role):
            return Participant(*(_span(m,prefix+'_'+k)for k in('name','ref','mass','kind','texture','role')),role)
        ps=(entity('s','sender'),entity('r','recipient'))
        if ps[0].identity.text(raw)==ps[1].identity.text(raw):return None
        if any(not 0<=int(x.measurement.text(raw))<=20 for x in ps):return None
        is_a=m.group('ask_a')is not None
        return Frame(raw,ps,_span(m,'context'),_span(m,'question'),_span(m,'ask_a'if is_a else'ask_b'),
                     None if is_a else _span(m,'property'),template)
    return None

def observed_state(bits):
    a,b,c=bits
    return (3+4*a,'metal'if b==0 else'wood','smooth'if c==0 else'rough')
def source(pair,orientation,context,states,query,task='identity',template=0,split='fit',category='train',window=0,override=None):
    if task not in TASKS or orientation not in (0,1)or context not in (0,1)or query not in (0,1)or template not in (0,1,2):
        raise ValueError('fixed source design')
    canonical=tuple(sorted(pair))
    if len(set(canonical))!=2 or any(i not in range(len(NAMES))for i in canonical):raise ValueError('distinct refs')
    def entity(i):
        ref=canonical[i];mass,kind,texture=observed_state(states[i])
        if override is not None and i in override:
            mass,kind,texture=override[i]
        return f'{NAMES[ref]} ref R{ref:02d} mass {mass} tags {kind} {texture}'
    sender,receiver=entity(orientation),entity(1-orientation)
    body=(f'{sender} sent a parcel to {receiver}.'if template==0 else f'{receiver} received a parcel from {sender}.' if template==1 else f'parcel from {sender} reached {receiver}.')
    q=f'Who {"received"if query else"sent"} the parcel?'if task=='identity'else f'Report the {"recipient"if query else"sender"} {"badge color"if task=="badge"else task}.'
    raw=f'{"Night"if context else"Dawn"} file: {body} {q}'.encode()
    if parse(raw)is None:raise AssertionError('invalid generated source')
    return Source('v7-'+sha(raw)[:32],0,raw,split,category,window,task)

def pair_group(raw):
    f=parse(raw)
    if f is None:return None
    return tuple(p.identity.text(raw)for p in f.canonical)

def core_key(raw):
    f=parse(raw)
    if f is None:return None
    return ('parcel_transfer',tuple((p.identity.text(raw),p.measurement.text(raw),p.kind.text(raw),p.texture.text(raw))for p in f.participants))

def relation_key(raw):
    f=parse(raw)
    if f is None:return None
    return (f.situation.text(raw),core_key(raw))

def source_family(raw):
    """Relation episode+surface family. Query variants do not create new family."""
    f=parse(raw)
    if f is None:return None
    return (relation_key(raw),f.template)

def observed_components(raw):
    f=parse(raw)
    if f is None:return ()
    return tuple((f.situation.text(raw),p.identity.text(raw),p.measurement.text(raw),p.kind.text(raw),p.texture.text(raw))for p in f.participants)

def observations(src):
    f=parse(src.raw)
    if f is None:raise ValueError('unknown source grammar')
    out=tuple(Observation(src.source_id,src.revision,src.raw,p.identity,
                          (AField('mass',p.measurement,0.,20.),),
                          (BField('kind',p.kind.text(src.raw),True,p.kind),BField('texture',p.texture.text(src.raw),True,p.texture)),
                          p.role_marker,(f.situation,f.query_marker,*(()if f.property_marker is None else(f.property_marker,))),f.path)
              for p in f.participants)
    for o in out:o.validate()
    return out

@dataclass(frozen=True)
class Target:
    response:str|None
    provenance:str
    source_span:tuple[int,int]|None
    queried_ref:str|None
    requires_learned_rule:bool
    requires_independent_component:bool
    component_receipt:str|None=None

def teacher(raw,*,qualified_badges=None,unknown_ref=False):
    """Teacher/evaluation only. Hidden arbitrary badge needs separate acquired component receipt.
    Role selection is grammar-supplied task definition, not acquired knowledge.
    """
    f=parse(raw)
    if f is None:return Target(None,'unknown_grammar',None,None,False,False)
    p=f.participants[int(f.query_marker.text(raw)in('received','recipient'))]
    ref=p.identity.text(raw)
    if unknown_ref:return Target(None,'unknown_ref_geometry_only',None,ref,False,False)
    field='identity'if f.property_marker is None else f.property_marker.text(raw)
    if field=='badge color':
        known=(qualified_badges or{}).get(ref)
        # Runner supplies independently verified prior learned component (response,receipt SHA).
        if not (isinstance(known,tuple)and len(known)==2 and type(known[0])is str and known[0] and type(known[1])is str
                and re.fullmatch('[0-9a-f]{64}',known[1])):
            return Target(None,'hidden_arbitrary_badge_not_identifiable',None,ref,True,True)
        return Target(known[0],'independently_qualified_badge_component',None,ref,True,True,known[1])
    s={'identity':p.name,'mass':p.measurement,'kind':p.kind,'texture':p.texture}[field]
    return Target(s.text(raw),'exact_literal_span_transferable_query_rule',(s.start,s.end),ref,True,False)

def inventory(task='identity',*,pilot=False):
    """Full source panel. Held categories distinct. All known-ref novelty at same situation.
    Pilot keeps two families per split, four local fact states, and no two-window property qualification.
    """
    if task not in TASKS:raise ValueError('task')
    train=[];held=[]
    pairs_by={'fit':FIT_PAIRS[:2]if pilot else FIT_PAIRS,'cal':CAL_PAIRS[:2]if pilot else CAL_PAIRS}
    states=(STATES[0],STATES[3],STATES[5],STATES[6])if pilot else STATES
    for split,pairs in pairs_by.items():
        for j,pair in enumerate(pairs):
            window=j//2
            for ctx,ori,state,query in product(range(2),range(2),states,range(2)):
                train.append(source(pair,ori,ctx,(state,state),query,task,0,split,'train',window))
            # Known semantic relation, new surface template and new source family.
            for ctx,ori,query in product(range(2),range(2),range(2)):
                s=states[(ctx+j)%len(states)]
                held.append(source(pair,ori,ctx,(s,s),query,task,1,'heldout','known_relation_paraphrase',-1))
            # Each individual local fact tuple was observed at same ref/context; pair tuple never observed.
            for ctx,ori,query in product(range(2),range(2),range(2)):
                i=(ctx+j)%len(states);a,b=states[i],states[(i+1)%len(states)]
                held.append(source(pair,ori,ctx,(a,b),query,task,0,'heldout','new_fact_composition',-1))
            # New verified visible A, B category and category texture values; no hidden label assumptions.
            for ctx,field in product(range(2),('mass','kind','texture')):
                base=states[0];m,k,t=observed_state(base)
                value={'mass':(11,k,t),'kind':(m,'stone',t),'texture':(m,k,'matte')}[field]
                # Independently cross both orientations/questions, including novel-bearing and control ref.
                for ori,query in product(range(2),range(2)):
                    held.append(source(pair,ori,ctx,(base,base),query,task,0,'heldout','new_verified_attribute_'+field,-1,{0:value}))
        refs=[i for p in pairs for i in p]
        # Distinct known-role pair (unordered pair itself absent from train). Same facts and context already observed.
        novel=[(refs[0],refs[2]),(refs[1],refs[3])]
        if not pilot:novel += [(refs[4],refs[6]),(refs[5],refs[7])]
        for pair in novel:
            for ctx,ori,query in product(range(2),range(2),range(2)):
                st=states[(ctx+pair[0]//2)%len(states)]
                held.append(source(pair,ori,ctx,(st,st),query,task,0,'heldout','new_ordered_role_pair',-1))
    for pair in UNKNOWN_PAIRS:
        for ctx,ori,query in product(range(2),range(2),range(2)):
            st=states[0]
            held.append(source(pair,ori,ctx,(st,st),query,task,0,'heldout','unknown_ref_geometry',-1))
    rows=tuple(train+held)
    if len({s.raw for s in rows})!=len(rows):raise AssertionError('duplicate raw source')
    return rows

class CoreGeometry:
    """V6-style deterministic diagnostic on V7 exact observations. Not native authority."""
    def __init__(self,seed=0):
        self.atlas=TypedAtlas64(seed=seed)
        l=TrajectoryLayout()
        self.s={
            'identity_common':SignedSketch(seed,1001,20,l.identity_common),
            'role_contrast':SignedSketch(seed,1002,20,l.role_contrast),
            'directed_path':SignedSketch(seed,1003,400,l.directed_path),
            'fact_common':SignedSketch(seed,1004,20,l.fact_common),
            'fact_role':SignedSketch(seed,1005,20,l.fact_role)}
    def encode(self,src):
        vs=[self.atlas._raw_blocks(o)[1]for o in observations(src)]
        a,b=[v['identity']for v in vs];f,g=[np.concatenate((v['a'],v['b']))for v in vs]
        xs=((a+b)/np.sqrt(2),(a-b)/np.sqrt(2),(np.outer(a,b)-np.outer(b,a)).ravel()/np.sqrt(2),(f+g)/np.sqrt(2),(f-g)/np.sqrt(2))
        return np.concatenate([s.apply(x)for s,x in zip(self.s.values(),xs)])

def certificate(rows,seeds=(3713,3719,3727)):
    train=[s for s in rows if s.split in ('fit','cal')];held=[s for s in rows if s.split=='heldout']
    assert len({s.raw for s in rows})==len(rows)
    families={split:{source_family(s.raw)for s in rows if s.split==split}for split in ('fit','cal','heldout')}
    assert not families['fit']&families['cal'] and not families['fit']&families['heldout'] and not families['cal']&families['heldout']
    refs={split:{ref for s in rows if s.split==split for ref in pair_group(s.raw)}for split in ('fit','cal')}
    assert not refs['fit']&refs['cal']
    trained_ref=refs['fit']|refs['cal'];pair_seen={pair_group(s.raw)for s in train};core_seen={core_key(s.raw)for s in train}
    rel_seen={relation_key(s.raw)for s in train};components={c for s in train for c in observed_components(s.raw)}
    seen_ref_ctx={(c[0],c[1])for c in components}
    cat=defaultdict(list)
    for s in held:
        c=s.category
        if c=='unknown_ref_geometry':assert not set(pair_group(s.raw))&trained_ref
        else:
            assert set(pair_group(s.raw))<=trained_ref
            assert all((z[0],z[1])in seen_ref_ctx for z in observed_components(s.raw))
            if c=='known_relation_paraphrase':assert relation_key(s.raw)in rel_seen and core_key(s.raw)in core_seen
            else:
                assert relation_key(s.raw)not in rel_seen and core_key(s.raw)not in core_seen
                if c=='new_ordered_role_pair':assert pair_group(s.raw)not in pair_seen
                if c in ('new_ordered_role_pair','new_fact_composition'):assert all(z in components for z in observed_components(s.raw))
                if c.startswith('new_verified_attribute'):assert any(z not in components for z in observed_components(s.raw))
        cat[c].append(s)
    nearest={}
    for seed in seeds:
        enc=CoreGeometry(seed);tv=np.stack([enc.encode(s)for s in train]);report={}
        for c,rs in cat.items():
            ds=[float(np.min(np.linalg.norm(tv-enc.encode(s),axis=1)))for s in rs]
            report[c]={'rows':len(ds),'exact_core_collisions':sum(d==0 for d in ds),'min_l2':min(ds),'mean_l2':float(np.mean(ds))}
        nearest[str(seed)]=report
    target=Counter()
    # Within each exact unordered participant/fact/context episode, both role orientations and both query roles.
    for c,rs in cat.items():
        episodes=defaultdict(set)
        for s in rs:
            f=parse(s.raw);k=(f.situation.text(s.raw),tuple(observed_components(s.raw)[i]for i in sorted(range(2),key=lambda j:f.participants[j].identity.text(s.raw))))
            episodes[k].add((int(f.participants[0].identity.text(s.raw)>f.participants[1].identity.text(s.raw)),int(f.query_marker.text(s.raw)in ('received','recipient'))))
        assert all(v==set(product(range(2),repeat=2))for v in episodes.values()),c
    for seed,report in nearest.items():
        assert all(v['exact_core_collisions']==(v['rows']if c=='known_relation_paraphrase'else 0)for c,v in report.items()),seed
    for s in rows:
        t=teacher(s.raw,unknown_ref=s.category=='unknown_ref_geometry')
        target[t.provenance]+=1
        if t.source_span:
            a,b=t.source_span;assert s.raw[a:b].decode()==t.response
        if s.task=='badge':assert t.response is None
    return dict(rows=len(rows),splits=dict(Counter(s.split for s in rows)),categories=dict(Counter(s.category for s in rows)),
                source_family_counts={k:len(v)for k,v in families.items()},fit_cal_ref_counts={k:len(v)for k,v in refs.items()},
                target_provenance=dict(target),nearest_core=nearest,
                records=[dict(source=s.source_id,raw=s.prompt,raw_sha=s.digest,split=s.split,category=s.category,window=s.window,task=s.task,
                              family_sha=sha(canon(source_family(s.raw))),core_sha=sha(canon(core_key(s.raw))),target=teacher(s.raw,unknown_ref=s.category=='unknown_ref_geometry').__dict__)for s in rows])
