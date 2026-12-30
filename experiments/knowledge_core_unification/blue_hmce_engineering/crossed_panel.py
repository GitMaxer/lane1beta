"""Prospective V4 literal source panel: disentangled source witnesses, not a learned parser.

The generator's design metadata and teacher are not inputs to geometry.
All factor and observation values derive from complete grammar-matched bytes.
"""
from __future__ import annotations
from dataclasses import dataclass,replace
from itertools import product
import hashlib,json,re
from collections import Counter
import numpy as np
from typed_geometry import Observation,Span,AField,BField
from typed_credit_basis import LiteralFactor,NativeReadWitness

AXES=('orientation','template','context','query','quantitative','categorical','alias')
SPLIT_GROUPS={'fit':(0,1),'cal':(2,3),'heldout':(4,5)}
# Matched homonyms across groups on purpose; literal ref, not display name, anchors identity.
NAMES=(('Clara','Oscar','Cora'),('Diana','Felix','Dina'),('Nora','Harry','Nina'))
COLORS=('amber','pink','silver','gold','orange','green','purple','blue','red','white','black','brown')
def sha(b):return hashlib.sha256(b).hexdigest()
def _s(m,key):return Span(*m.span(key))
def _entity(p):
    p=p.encode()
    return rb'(?P<%s_name>[A-Z][a-z]{1,15}) ref (?P<%s_ref>R[0-9]{2}) mass (?P<%s_mass>[0-9]{1,2}) tags (?P<%s_kind>[a-z]{2,16}) (?P<%s_texture>[a-z]{2,16})'%((p,)*5)
_Q=rb'(?P<question>Who (?P<ask>sent|received) the parcel\?|Report the (?P<ask_b>sender|recipient) badge color\.)'
_CTX=rb'(?P<context>Dawn|Night) file: '
S,R=_entity('s'),_entity('r')
_PATTERNS=(
    re.compile(_CTX+S+rb' (?P<s_role>sent) a parcel (?P<r_role>to) '+R+rb'\. '+_Q),
    re.compile(_CTX+R+rb' (?P<r_role>received) a parcel (?P<s_role>from) '+S+rb'\. '+_Q),
)
@dataclass(frozen=True)
class Participant:
    name:Span
    identity:Span # opaque reference explicitly observed in bytes
    measurement:Span
    kind:Span
    texture:Span
    role_marker:Span
    grammatical_role:str

@dataclass(frozen=True)
class Frame:
    raw:bytes
    participants:tuple[Participant,Participant] # grammatical sender, receiver; no requested selection
    situation:Span
    question:Span
    query_marker:Span
    template:int
    @property
    def path(self):
        return tuple(sorted((self.situation,self.query_marker,*[s for p in self.participants for s in (p.name,p.identity,p.role_marker)]),key=lambda s:s.start))
    @property
    def canonical(self):return tuple(sorted(self.participants,key=lambda p:p.identity.text(self.raw)))

@dataclass(frozen=True)
class Source:
    source_id:str
    revision:int
    raw:bytes
    split:str # fit/cal/heldout
    group:int # audit only
    bits:tuple[int,...] # audit only
    phase:str # A/B separate teacher panels, audit only
    @property
    def prompt(self):return self.raw.decode()
    @property
    def digest(self):return sha(self.raw)
    @property
    def template(self):
        f=parse(self.raw)
        if f is None:raise ValueError("unwitnessed source")
        return f.template

def parse(raw:bytes)->Frame|None:
    if type(raw)is not bytes:raise TypeError('exact bytes required')
    if not 0<len(raw)<=4096:return None
    for template,pattern in enumerate(_PATTERNS):
        m=pattern.fullmatch(raw)
        if m is None:continue
        def pfx(p,role):
            return Participant(*(_s(m,p+'_'+k)for k in ('name','ref','mass','kind','texture','role')),role)
        participants=(pfx('s','sender'),pfx('r','recipient'))
        if participants[0].identity.text(raw)==participants[1].identity.text(raw):return None
        if any(not 0<=int(p.measurement.text(raw))<=20 for p in participants):return None
        q='ask' if m.group('ask')is not None else 'ask_b'
        return Frame(raw,participants,_s(m,'context'),_s(m,'question'),_s(m,q),template)
    return None

def source(group,bits,phase='A'):
    if group not in range(6)or len(bits)!=len(AXES)or any(b not in (0,1)for b in bits)or phase not in ('A','B'):raise ValueError('design coordinates')
    orientation,template,context,query,number,category,alias=bits
    names=NAMES[group//2]
    def obj(i):
        # The measured values of canonical participant zero vary independently.
        name=names[2]if i==0 and alias else names[i]
        mass=(3+4*number)if i==0 else 9
        kind=('metal' if not category else 'wood')if i==0 else 'cloth'
        texture='smooth' if i==0 else 'rough'
        return f'{name} ref R{2*group+i:02d} mass {mass} tags {kind} {texture}'
    sender,receiver=obj(orientation),obj(1-orientation)
    body=f'{sender} sent a parcel to {receiver}.'if template==0 else f'{receiver} received a parcel from {sender}.'
    q=f'Who {"received" if query else "sent"} the parcel?'if phase=='A'else f'Report the {"recipient" if query else "sender"} badge color.'
    raw=f'{"Night" if context else "Dawn"} file: {body} {q}'.encode()
    if parse(raw)is None:raise AssertionError('generated invalid source')
    split=next(k for k,v in SPLIT_GROUPS.items()if group in v)
    return Source('crossed-'+sha(raw)[:32],0,raw,split,group,tuple(bits),phase)

def star():
    """Foldover star + eight fixed orientation×query balance rows (24 tuples)."""
    n=len(AXES)
    zero=(0,)*n;one=(1,)*n
    balance=((1,0,1,0,1,0,0),(1,1,0,0,1,0,0),(0,1,0,1,0,1,0),(0,0,1,1,0,0,1))
    return tuple(sorted({zero,one,*[tuple(int(i==j)for i in range(n))for j in range(n)],*[tuple(int(i!=j)for i in range(n))for j in range(n)],*balance,*[tuple(1-b for b in x)for x in balance]}))

def extra_held():
    """Eight unseen mixed combinations; exact bitwise complements, fixed up front."""
    starts=((1,1,0,0,0,0,0),(1,0,1,0,0,0,0),(0,1,0,0,0,1,0),(0,0,0,0,1,1,0))
    return tuple(sorted({*starts,*[tuple(1-b for b in x)for x in starts]}))

def inventory(phase='A',full=False):
    base=tuple(product((0,1),repeat=len(AXES)))if full else star()
    return tuple(source(g,x,phase)for g in range(6)for x in (*base,*(()if full or g<4 else extra_held())))

def pilot_inventory(phase='A'):
    """Read-only preflight: 12 rows/group, target-balanced but not marginal-factor balanced.
    Do not substitute for main causal panel; fewer matched pairs and no held compositions.
    """
    base=((0,)*7,*[tuple(int(i==j)for i in range(7))for j in range(7)])
    balance=((1,0,1,0,1,0,0),(1,1,0,0,1,0,0),(0,1,0,1,0,1,0),(0,0,1,1,0,0,1))
    return tuple(source(g,x,phase)for g in range(6)for x in (*base,*balance))

def composition_inventory(phase="A"):
    """Native eval-only: unseen mixed combinations of FIT/CAL refs. Never feed into V3 independent group holdout."""
    return tuple(replace(source(g,x,phase),split="composition")for g in range(4)for x in extra_held())

def factors(raw):
    f=parse(raw)
    if f is None:raise ValueError('unwitnessed source grammar')
    p=f.canonical; actual=f.participants
    masked=(f.situation,f.question,*[s for q in p for s in (q.name,q.identity,q.measurement,q.kind,q.texture)])
    return (
        LiteralFactor('identity_set',tuple(q.identity for q in p),'unordered'),
        LiteralFactor('orientation',tuple(q.identity for q in actual),'rank_order'),
        LiteralFactor('template',masked,'masked'),
        LiteralFactor('context',(f.situation,)),
        LiteralFactor('query',(f.query_marker,)),
        LiteralFactor('quantitative',tuple(q.measurement for q in p)),
        LiteralFactor('categorical',tuple(s for q in p for s in (q.kind,q.texture))),
        LiteralFactor('alias',tuple(q.name for q in p)),
    )

def relation_key(raw:bytes):
    """Literal-source relation equivalence for G1; excludes question/teacher/template/alias.
    Includes actual role-bound ref and measured facts, and exact context.
    Grammar declares parcel transfer; not autonomous extraction of arbitrary relations.
    """
    f=parse(raw)
    if f is None:return None
    participants=tuple((p.identity.text(raw),p.measurement.text(raw),p.kind.text(raw),p.texture.text(raw))for p in f.participants)
    return ('parcel_transfer',f.situation.text(raw),participants)

def relation_eval(phase='A'):
    """Eval-only known entities: separate novel physical relation vs learned relation paraphrase.
    No source bytes overlap; relation sameness is computed from actual literal key.
    """
    known={relation_key(s.raw)for s in inventory(phase)if s.split in ('fit','cal')}
    novel=[];same=[]
    for src in composition_inventory(phase):
        (same if relation_key(src.raw)in known else novel).append(src)
    return {'known_relation_new_source':tuple(same),'novel_relation_combination':tuple(novel)}

def observations(src:Source)->tuple[Observation,Observation]:
    """Both participants. Stable literal reference anchors; display aliases remain evidence."""
    f=parse(src.raw)
    if f is None:raise ValueError('unwitnessed source')
    out=tuple(Observation(src.source_id,src.revision,src.raw,p.identity,
                          (AField('mass',p.measurement,0.,20.),),
                          (BField('kind',p.kind.text(src.raw),True,p.kind),BField('texture',p.texture.text(src.raw),True,p.texture),BField('display',p.name.text(src.raw),True,p.name)),
                          p.role_marker,(f.situation,f.query_marker),f.path)for p in f.participants)
    for o in out:o.validate()
    return out

def read_witness(src,read,eventful,reference,position=0):
    """Native trace bridge. Source split is assignment only, never geometric input."""
    if src.split=="composition":raise ValueError("composition is native eval-only; not independent V3 holdout")
    return NativeReadWitness.from_array(src.source_id,src.revision,src.raw,position,src.split,factors(src.raw),'identity_set',np.asarray(read),eventful,'archived_native',reference)

def required_response(raw):
    """Teacher-only helper; never called by parse/factors/observations/read_witness.
    A target canonical name (alias-free); B arbitrary badge absent from raw.
    """
    f=parse(raw)
    if f is None:raise ValueError('invalid teacher source')
    marker=f.query_marker.text(raw)
    p=f.participants[int(marker in ('received','recipient'))]
    ref=int(p.identity.text(raw)[1:])
    if not 0<=ref<len(COLORS):raise ValueError('outside declared teacher inventory')
    return NAMES[ref//4][ref%2]if marker in ('sent','received')else COLORS[ref]

def certificate(rows):
    """Exact source factor crossing, held exclusivity, no physical evidence claimed."""
    if len({s.raw for s in rows})!=len(rows)or len({s.source_id for s in rows})!=len(rows):raise ValueError('duplicate sources')
    vals={s.source_id:{f.name:f.value(s.raw)for f in factors(s.raw)}for s in rows}
    split_groups={k:{vals[s.source_id]['identity_set']for s in rows if s.split==k}for k in SPLIT_GROUPS}
    for a,b in (('fit','cal'),('fit','heldout'),('cal','heldout')):
        if split_groups[a]&split_groups[b]:raise ValueError('group leakage')
    output={}
    for split in SPLIT_GROUPS:
        subset=[s for s in rows if s.split==split]
        axis_pairs={}
        for factor in vals[subset[0].source_id]:
            pairs=[];used=set()
            for i,a in enumerate(subset):
                av=vals[a.source_id]
                for b in subset[i+1:]:
                    bv=vals[b.source_id]
                    if [k for k in av if av[k]!=bv[k]]==[factor]:pairs.append((a,b))
            selected=[]
            def key(pair):
                a,b=pair;groups=tuple(sorted({sha(json.dumps(vals[x.source_id]['identity_set'],sort_keys=True,separators=(',',':'),ensure_ascii=False).encode())for x in pair}))
                return groups,a.source_id,b.source_id,0
            for a,b in sorted(pairs,key=key):
                if a.source_id in used or b.source_id in used:continue
                selected.append((a,b));used.update((a.source_id,b.source_id))
            axis_pairs[factor]={'candidate_pairs':len(pairs),'disjoint_pairs':len(selected),
                'independent_groups':len({vals[x.source_id]['identity_set']for p in selected for x in p}),
                'pair_sources':[[a.source_id,b.source_id]for a,b in selected]}
        output[split]={'rows':len(subset),'groups':len(split_groups[split]),'pair_coverage':axis_pairs,
            'bit_high_counts':{k:sum(s.bits[i]for s in subset)for i,k in enumerate(AXES)},
            'teacher_balance':dict(Counter(required_response(s.raw)for s in subset))}
    fitbits={s.bits for s in rows if s.split in ('fit','cal')}
    novel=[s for s in rows if s.split=='heldout'and s.bits not in fitbits]
    return {'scope':'source witness design only; zero native reads or writes','rows':len(rows),'splits':output,
            'held_novel_combinations':len({s.bits for s in novel}),'held_novel_rows':len(novel),
            'records':[{'source_id':s.source_id,'raw_sha':s.digest,'raw':s.prompt,'split':s.split,'group':s.group,'bits':s.bits,'phase':s.phase,
                        'observations_sha':[o.receipt_sha()for o in observations(s)]}for s in rows]}

if __name__=='__main__':
    import argparse
    a=argparse.ArgumentParser();a.add_argument('--out',required=True);a.add_argument('--full',action='store_true');args=a.parse_args()
    out={phase:certificate(inventory(phase,args.full))for phase in ('A','B')}
    if not args.full:
        for phase in out:
            out[phase]['read_only_pilot']=certificate(pilot_inventory(phase))
            rows=composition_inventory(phase); existing={s.raw for s in inventory(phase)}
            assert not existing.intersection(s.raw for s in rows)
            out[phase]['relation_eval']={k:[s.source_id for s in v]for k,v in relation_eval(phase).items()}
            out[phase]['composition_eval_only']={'rows':len(rows),'groups':len({s.group for s in rows}),
                'novel_combinations':len({s.bits for s in rows}),'teacher_balance':dict(Counter(required_response(s.raw)for s in rows)),
                'records':[{'source_id':s.source_id,'raw_sha':s.digest,'raw':s.prompt,'split':s.split,'group':s.group,'bits':s.bits,'phase':s.phase}for s in rows]}
    with open(args.out,'w')as fo:json.dump(out,fo,indent=2,sort_keys=True);fo.write('\n')
    for phase,o in out.items():
        print(phase,o['rows'],'novel',o['held_novel_rows'])
        for split,s in o['splits'].items():print(split,s['rows'],s['groups'],{k:(p['disjoint_pairs'],p['independent_groups'])for k,p in s['pair_coverage'].items()})
