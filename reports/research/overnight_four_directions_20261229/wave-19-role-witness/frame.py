"""Restricted typed frame evidence. Not a general parser or semantic equivalence model."""
import re,hashlib,json
from collections import Counter
from layout import raw
VERBS={'follow':('follows','followed'),'greet':('greets','greeted'),'visit':('visits','visited'),'help':('helps','helped')}
ACTIVE={v[0]:k for k,v in VERBS.items()};PASSIVE={v[1]:k for k,v in VERBS.items()}
FIELDS={'relation','agent','patient'}
NAME=r'[^\W\d_]+(?:[-][^\W\d_]+)*'

def valid_name(x):return isinstance(x,str) and re.fullmatch(NAME,x,re.UNICODE) is not None

def span(text,start,end):return (len(text[:start].encode('utf-8')),len(text[:end].encode('utf-8')))

def result(text,kind,relation,agent,patient,ar,pr,rr):
    if relation not in VERBS or not valid_name(agent) or not valid_name(patient):return None
    if agent==patient:return None # not a licensed reflexive construction in this grammar
    b=text.encode('utf-8');ar=tuple(ar);pr=tuple(pr);rr=tuple(rr)
    if any(not 0<=a<z<=len(b) for a,z in (ar,pr,rr)):return None
    if b[ar[0]:ar[1]].decode()!=agent or b[pr[0]:pr[1]].decode()!=patient:return None
    return dict(kind=kind,frame=(relation,agent,patient),agent_span=ar,patient_span=pr,relation_span=rr,source_sha=hashlib.sha256(b).hexdigest())

def regex_parse(text):
    """Instrument A: full-match grammar and original byte offsets."""
    if not isinstance(text,str) or not text or text!=text.strip():return None
    m=re.fullmatch(fr'(?P<a>{NAME}) (?P<r>follows|greets|visits|helps) (?P<p>{NAME})',text,re.UNICODE)
    if m:return result(text,'active',ACTIVE[m['r']],m['a'],m['p'],span(text,*m.span('a')),span(text,*m.span('p')),span(text,*m.span('r')))
    m=re.fullmatch(fr'(?P<p>{NAME}) is (?P<r>followed|greeted|visited|helped) by (?P<a>{NAME})',text,re.UNICODE)
    if m:return result(text,'passive',PASSIVE[m['r']],m['a'],m['p'],span(text,*m.span('a')),span(text,*m.span('p')),span(text,*m.span('r')))
    field=re.compile(fr'(?P<key>relation|agent|patient)=(?P<value>{NAME})',re.UNICODE)
    ms=list(field.finditer(text))
    if len(ms)!=3 or '|'.join(x.group() for x in ms)!=text or set(x['key'] for x in ms)!=FIELDS:return None
    d={m['key']:m for m in ms};return result(text,'typed',d['relation']['value'],d['agent']['value'],d['patient']['value'],span(text,*d['agent'].span('value')),span(text,*d['patient'].span('value')),span(text,*d['relation'].span('value')))

def token_parse(text):
    """Instrument B: independent exact split, role-slot grammar, byte offsets."""
    if not isinstance(text,str) or not text or text!=text.strip():return None
    if '|' in text or '=' in text:
        fields=text.split('|');d={};off=0
        if len(fields)!=3:return None
        for f in fields:
            if f.count('=')!=1:return None
            k,v=f.split('=');b0=off+len(k.encode('utf-8'))+1;b1=b0+len(v.encode('utf-8'))
            if k not in FIELDS or k in d:return None
            d[k]=(v,(b0,b1));off=b1+1
        if set(d)!=FIELDS:return None
        return result(text,'typed',d['relation'][0],d['agent'][0],d['patient'][0],d['agent'][1],d['patient'][1],d['relation'][1])
    words=text.split(' ');offsets=[];off=0
    for w in words:
        z=off+len(w.encode('utf-8'));offsets.append((off,z));off=z+1
    if len(words)==3 and words[1] in ACTIVE:return result(text,'active',ACTIVE[words[1]],words[0],words[2],offsets[0],offsets[2],offsets[1])
    if len(words)==5 and words[1]=='is' and words[3]=='by' and words[2] in PASSIVE:return result(text,'passive',PASSIVE[words[2]],words[4],words[0],offsets[4],offsets[0],offsets[2])
    return None

def witness(text,vocab=None,ids=None,a=regex_parse,b=token_parse):
    """Two implementation witnesses; common-mode grammar error is not eliminated."""
    x=a(text);y=b(text)
    if x is None or y is None:return None,'unrecognized_or_incomplete_frame'
    if x!=y:return None,'parser_disagreement'
    if vocab is not None:
        try:
            if ids is None or raw(vocab,list(ids))!=b' '+text.encode('utf-8'):return None,'source_byte_mismatch'
        except (ValueError,TypeError,KeyError,UnicodeError,IndexError):return None,'source_byte_mismatch'
    return x,'witnessed_structural_frame'

def forms(frame):
    r,a,p=frame;v,w=VERBS[r]
    return (f'{a} {v} {p}',f'{p} is {w} by {a}',f'relation={r}|agent={a}|patient={p}',f'patient={p}|relation={r}|agent={a}')

def key(frame,history):
    if frame is None or history is None:return None
    return json.dumps([*frame,*history],ensure_ascii=False,separators=(',',':')).encode('utf-8')

def canonical(frame):
    r,a,p=frame;return f'relation={r}|agent={a}|patient={p}'
