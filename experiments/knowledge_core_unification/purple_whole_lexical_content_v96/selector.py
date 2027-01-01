"""P96 content classification over exact complete lexical source spans.
Detached source-only candidate; no learned parser or actual address writer.
"""
from dataclasses import dataclass
import regex
from sidecar import Sidecar,ScopeTicket,require,sha

LOGICAL=frozenset(('not','no','never','without','before','after','while','until','and','or','if','unless','except','but','yes'))

@dataclass(frozen=True)
class Word:
    interval:tuple
    content_sha:str
    text:str
    classification:str
    sites:tuple
    support_ids:tuple
    aligned_literal:bool
    whitespace_overhang:bool

@dataclass(frozen=True)
class Selection:
    status:str
    ids:tuple
    sites:tuple
    words:tuple[Word,...]
    reason:str=''


def white(b):
    try:return all(c.isspace()for c in b.decode('utf-8','strict'))
    except UnicodeDecodeError:return False


def select(side,ticket,stop):
    require(type(side)is Sidecar and type(ticket)is ScopeTicket and isinstance(stop,frozenset),'typed whole-source selection')
    side.guard(ticket);words=[];sites=set();bad=[]
    for i in range(len(side.lexemes)):
        v=side.resolve(side.ref('lexeme',i,ticket),ticket);text=v.text;key=text.casefold()
        require(text is not None and v.grapheme_aligned,'complete lexical source')
        if key in LOGICAL:kind='logical'
        elif key in stop:kind='stop'
        elif v.lexical_type in ('numeric','alphanumeric') or len(regex.findall(r'\X',text))>=3:kind='content'
        else:kind='short_unqualified'
        support=tuple(p.token_ordinal for p in v.token_slices);ids=tuple(side.ids[j]for j in support)
        left=side.token_ends[support[0]];right=side.token_ends[support[-1]+1]
        prefix=side.presented[left:v.start];suffix=side.presented[v.end:right];overhang=bool(prefix or suffix)
        if kind in ('logical','content'):
            if not (white(prefix)and white(suffix)):
                bad.append((v.start,v.end));kind='ambiguous_support'
            else:sites.update(support)
        words.append(Word((v.start,v.end),v.content_sha,text,kind,support,ids,v.token_ids is not None,overhang))
    if bad:return Selection('REFUSE_AMBIGUOUS',(),(),tuple(words),'selected complete lexical word overlaps unrelated non-whitespace/partial bytes')
    ordered=tuple(sorted(sites));ids=tuple(side.ids[j]for j in ordered)
    if not ids:return Selection('NO_CONTENT',(),(),tuple(words),'no eligible complete lexical content or logical control')
    return Selection('COMPLETE',ids,ordered,tuple(words))
