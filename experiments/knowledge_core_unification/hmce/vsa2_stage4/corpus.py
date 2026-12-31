"""New held paraphrases and compositional observations for Stage 4.
Stage3 phrases 0:3 train; old phrase 3 calibration; new phrases below never
enter fit. Shared primitives in new compositional scenes are intentional.
All labels are authored supervision, not real-world factual testimony.
"""
from ..vsa2_stage3.corpus import PHRASES,TEMPLATES,TRIADS
from .concepts import Span,Branch
from ..schema import LABELS
NEW=(
"the focal element that organizes everything surrounding it",
"a heavily linked intersection serving numerous connections",
"a single link connecting two formerly isolated sections",
"a traversable series of adjoining locations",
"a densely connected local collection of members",
"an extremity attached to only one branch",
"an unexpectedly exceptional irregularity",
"an absent segment interrupting an otherwise complete chain",
"the one who performs the action",
"the entity that experiences the action's effect",
"the deed expressed by the verb",
"the implement employed for the task",
"a trait possessed by the described entity",
"the site of the occurrence",
"the factor responsible for the consequence",
"the end sought by the acting person",
"words used according to their ordinary meanings",
"a comparison that imports an image into another domain",
"an associated name substituted for the thing meant",
"apparent approval intended to communicate disapproval",
"an intentionally extreme overstatement",
"an emblem representing a notion",
"a formula following rigorous syntactic conventions",
"softer wording used to avoid bluntness",
"a starting assertion taken as given without demonstration",
"a result established through documented measurements",
"agreement reached among multiple independent parties",
"a possible explanation awaiting empirical verification",
"an individual appraisal rather than an established result",
"one person's recalled experience used as an illustration",
"an inherited traditional story of divine events",
"an invented report deliberately intended to deceive",
"a proposition unaffected by changing dates",
"an old record retained for historical reference",
"the very first appearance of the new structure",
"a situation applicable at this moment",
"a sustained direction in a time series",
"a periodically repeating pattern",
"an estimate of a state expected later",
"a rule superseded and no longer relevant",
"a signal actually detected by the senses",
"a conclusion reached using earlier premises",
"a spontaneous hunch not based on stated deductions",
"a witness's account of an occurrence",
"a claim resting on official specialist expertise",
"a custom handed down by earlier generations",
"a result measured after a deliberate controlled change",
"a stipulated premise used to construct an inquiry",
"a phenomenon among minute constituent units",
"one functional module in a composite assembly",
"an integrated whole of cooperating elements",
"a distributed graph of connected units",
"a characteristic shared across the entire domain",
"an explanation of the representation framework itself",
"a relationship-preserving correspondence between forms",
"a phenomenon spanning astronomical distances",
"an assertion describing a state of affairs",
"directions for carrying out a task in sequence",
"a requirement prescribing acceptable conduct",
"an appraisal against a quality criterion",
"an alert about possible harm",
"an informal shortcut that is useful without proof",
"a mechanism for creating new instances",
"words spoken to maintain social interaction",
)
assert len(NEW)==64
def clause(axis,state,stem,context=None):
    text=TEMPLATES[state].format(p=stem)
    return text if context is None else f'In {context}, {text[0].lower()+text[1:]}'
def training_rows():
    for axis,phrases in enumerate(PHRASES):
        for j,stem in enumerate(phrases):
            for state in range(4):
                yield dict(id=f'atom-{axis}-{j}-{state}',group=f'atom-{axis}-{j}',split='fit' if j<3 else 'cal_novel',
                           axis=axis,state=state,text=clause(axis,state,stem))
        for state in range(4):
            yield dict(id=f'novel-{axis}-{state}',group=f'novel-{axis}',split='held_novel',
                       axis=axis,state=state,text=clause(axis,state,NEW[axis]))
            yield dict(id=f'comp-cal-{axis}-{state}',group=f'comp-cal-{axis}',split='cal_comp',
                       axis=axis,state=state,text=clause(axis,state,phrases[state%3],f'calibration site {axis+101}'))
    for i,word in enumerate(("oak","flint","river","cloud","shell","cloth","copper","sand","rain","pebble","snow","wool","silk","chalk","glass","cedar")):
        for split,template in [('cal_ood','A photograph shows {} beside the window.'),('held_ood','There is {} next to the garden.')]:
            yield dict(id=f'{split}-{i}',group=f'{split}-{i}',split=split,axis=-1,state=-1,text=template.format(word))
def scenes(seed,n=128):
    import numpy as np
    rng=np.random.default_rng(seed)
    for i in range(n):
        axes=rng.choice(64,size=3,replace=False)
        # Entire held combinations and branch membership are absent from fit.
        # All clauses have distinct raw strings; labels are never passed to reader.
        branches=[];expected=[]
        nb=2 if i%2 else 1
        for b in range(nb):
            states=rng.integers(0,4,len(axes));spans=[];wanted=[]
            for j,(axis,state) in enumerate(zip(axes,states)):
                txt=clause(int(axis),int(state),PHRASES[axis][(i+j+b)%3],f'field session {9000+i}, review {b+1}')
                spans.append(Span(txt));wanted.append((int(axis),int(state)))
            branches.append(Branch(f'parse-{b}',1/nb,tuple(spans)));expected.append(tuple(wanted))
        yield f'held-scene-{i}',tuple(branches),tuple(expected)
def paired_scenes():
    """SYNARCH correlation fixture, actual native source clauses. Explicit
    levels are independently supplied from the controlled source record.
    No expected HKB target facet in text or grounded query.
    """
    from ..schema import INDEX
    a,b=INDEX['agent'],INDEX['metaphor']
    # two complete alternatives with equal marginals and distinct correlation.
    for case,xy in [('same',((0,0),(1,1))),('opposed',((0,1),(1,0))),('novel',((2,1),)),('reverse',((1,2),))]:
        branches=[];expected=[]
        for j,(x,y) in enumerate(xy):
            spans=(Span(clause(a,x,PHRASES[a][j%3],f'paired study {case} {j}'),30),
                   Span(clause(b,y,PHRASES[b][(j+1)%3],f'paired study {case} {j}'),12))
            branches.append(Branch(f'parse-{j}',1/len(xy),spans));expected.append(((a,x),(b,y)))
        yield case,tuple(branches),tuple(expected)

def role_scenes(seed):
    """Participant is independently grounded in a source span; actual role
    label comes from the learned classifier. Same names under reversed roles."""
    from ..schema import INDEX
    names=(('Mara','Talon'),('Inez','Bruno'),('Kian','Lotte'),('Pavel','Nadia'),('Asha','Rune'),('Ivo','Mina'),('Zora','Elian'),('Petra','Amin'))
    a,p=INDEX['agent'],INDEX['patient']
    for i,(l,r) in enumerate(names):
        for rev in (0,1):
            order=(l,r) if rev==0 else (r,l);ss=[]
            wanted=[]
            for j,(axis,identity) in enumerate(zip((a,p),order)):
                text=clause(axis,2,PHRASES[axis][(i+j)%3],f'role review {seed} scene {i} concerning {identity} reversal {rev}')
                ss.append(Span(text,participant=identity));wanted.append((axis,identity))
            yield f'role-{i}-{rev}',(Branch('roles',1.,tuple(ss)),),tuple(wanted)

def multi_scenes():
    """Three source facets and two independently learned output relations."""
    from ..schema import INDEX
    axes=tuple(INDEX[a] for a in ('agent','metaphor','current'))
    choices=(('three-A',((2,1,2),)),('three-B',((1,2,0),)),('three-C',((0,0,1),(2,1,2))))
    for name,xx in choices:
        bb=[];exp=[]
        for j,states in enumerate(xx):
            spans=tuple(Span(clause(a,s,PHRASES[a][(j+k)%3],f'multi record {name} interpretation {j}'),(30,12,22)[k]) for k,(a,s) in enumerate(zip(axes,states)))
            bb.append(Branch(f'parse-{j}',1/len(xx),spans));exp.append(tuple(zip(axes,states)))
        yield name,tuple(bb),tuple(exp)
