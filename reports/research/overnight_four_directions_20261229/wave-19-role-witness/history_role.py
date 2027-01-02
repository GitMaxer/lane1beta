"""Independent observed participant role channel for a restricted ambiguous source grammar."""
import re,hashlib,copy
from frame import NAME,VERBS,valid_name,witness,span,result,canonical
from role_scope import RoleScope
from witness import validated
from event_receipt import event_key,valid_event
from layout import raw
from context_live import ref_code

def role_declaration(text):
    """Independent field grammar for an earlier source event, no final prompt or answer."""
    if not isinstance(text,str):return None
    a=re.fullmatch(fr'(agent|patient)=({NAME})',text,re.UNICODE)
    sp=text.split('=')
    if a is None or len(sp)!=2 or sp[0] not in ('agent','patient') or not valid_name(sp[1]) or tuple(sp)!=(a[1],a[2]):return None
    return dict(role=a[1],filler=a[2],span=span(text,*a.span(2)))

def participant_inventory(text):
    """Two independent constructions for explicitly unordered participants only."""
    if not isinstance(text,str) or not text:return None
    m=re.fullmatch(fr'relation=(?P<r>{NAME})\|participants=(?P<a>{NAME}),(?P<b>{NAME})',text,re.UNICODE)
    if m is None:m=re.fullmatch(fr'participants=(?P<a>{NAME}),(?P<b>{NAME})\|relation=(?P<r>{NAME})',text,re.UNICODE)
    if m is None:return None
    sp=text.split('|')
    if len(sp)!=2 or any(x.count('=')!=1 for x in sp):return None
    fields=dict(x.split('=') for x in sp)
    if set(fields)!= {'relation','participants'}:return None
    ns=fields['participants'].split(',')
    if len(ns)!=2 or ns!=[m['a'],m['b']] or fields['relation']!=m['r'] or fields['relation'] not in VERBS or ns[0]==ns[1] or not all(valid_name(n) for n in ns):return None
    return dict(relation=m['r'],participants=tuple(ns),spans={m['a']:span(text,*m.span('a')),m['b']:span(text,*m.span('b'))},relation_span=span(text,*m.span('r')))

def resolve_with_history(text,vocab,ids,rows,onset,event_mode=False):
    """Actual independent prior role observations, not text parser output or retrieved answer."""
    try:
        if raw(vocab,list(ids))!=b' '+text.encode('utf-8'):return None,'source_byte_mismatch'
    except (ValueError,TypeError,KeyError,UnicodeError,IndexError):return None,'source_byte_mismatch'
    explicit,_=witness(text,vocab,ids);inv=participant_inventory(text)
    if explicit is None and inv is None:return None,'unrecognized_or_incomplete_frame'
    try:hist=event_key(rows or [],onset,vocab) if event_mode else validated(rows or [],onset,vocab)
    except (ValueError,TypeError,KeyError,UnicodeError,IndexError):return None,'missing_or_gap'
    if hist is None:return None,'missing_or_gap'
    declarations=[role_declaration(z['text']) for z in rows[-2:]]
    if any(x is None for x in declarations):return None,'missing_role_witness'
    if {x['role'] for x in declarations}!={'agent','patient'}:return None,'duplicate_role_witness'
    by={x['role']:x['filler'] for x in declarations};a,p=by['agent'],by['patient']
    if a==p:return None,'reflexive_outside_scope'
    if explicit is not None:
        if explicit['frame'][1:]!=(a,p):return None,'text_witness_conflict'
        frame=copy.deepcopy(explicit)
    else:
        if set(inv['participants'])!={a,p}:return None,'participant_witness_conflict'
        frame=result(text,'witnessed_participants',inv['relation'],a,p,inv['spans'][a],inv['spans'][p],inv['relation_span'])
        if frame is None:return None,'invalid_participant_witness'
    frame['independent_prior_witness']=[dict(x,event_text=z['text'],event_ids=list(z['ids']),start=z['start'] if event_mode else z['tick'],end=z['end'] if event_mode else z['tick'],seal=z['seal']) for x,z in zip(declarations,rows[-2:])]
    return frame,'independently_witnessed_roles'

class HistoryRoleScope(RoleScope):
    def resolve_frame(self,text,rows=None,onset=None,ids=None):
        return resolve_with_history(text,self.vocab,self.c.encode_text(text) if ids is None else ids,rows,onset,self.event_mode)
    def source_code(self,c,hf,text):return ref_code(c,hf,text) # no role without actual prior observations
    def source_code_for_history(self,c,hf,text,rows,onset):
        f,_=self.resolve_frame(text,rows,onset)
        return ref_code(c,hf,canonical(f['frame']) if f is not None else text)
