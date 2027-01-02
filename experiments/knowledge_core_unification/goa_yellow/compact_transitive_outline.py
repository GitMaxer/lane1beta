"""Optional compact lossless SCC witness outline (no authority, no native API).

Fixed positional schema + interned exact text and law declarations. Actual
current complete/selected witness qualification is shared with the verbose
outline; no verbose JSON/hash on the compact build path. Raw existing 512
cue bytes retained, no geometry or physical source claim. Bounded decoder
returns diagnostic semantic payload, never a stock Request or trusted fact.
"""
from dataclasses import dataclass
from hashlib import sha256
import json
from .transitive_witness_outline import (
    OutlineBudget,_Meter,_Refuse,_Cap,_exact,_build_transitive_outline,_valid_current,MAX_TEXT)
from .goa_native import _validate_cue
from .proofs import MAX_WORK
from .recursive_reasoning import RecursiveBudget
from .law_catalog import CatalogBudget

MAGIC=b'GOA-TWO2\x00'
VERSION='goa.transitive-witness-outline.v1'
MAX_TEXT_TABLE=8192
MAX_INT=10**9
# Fixed explicit field order; compact representation is not an implicit
# reflection-dependent wire. Tuple components are canonical positional rows.
S='text'; I='int'; B='bool'; O='optional'
def opt(s):return (O,s)
def seq(s,cap):return ('seq',s,cap)
def row(**kw):return ('row',tuple(kw.items()))
def tup(*fields):return ('tuple',fields)
PAIR=tup(S,S)
SNAP=row(owner=S,generation=S,context=S,scope_version=S)
CAT=row(owner=S,generation=S,context=S,scope_version=S,catalog_digest=S,law_count=I,source_sha256=S)
QUERY=row(subject=S,predicate=S,object=opt(S))
ALT=row(object=S,status=S,rank_bound=I)
CLAIM=row(subject=S,predicate=S,object=S)
NODE=row(id=I,claim=CLAIM,rank=I,kind=S,children=seq(I,'max_nodes'),guard=opt(I),law=opt(S),receipt_indices=seq(I,'max_receipts'))
FACT=row(fact=row(id=S,subject=S,predicate=S,object=S,context=S,source=S,version=S,polarity=I,status=S,functional=B,scope_version=S),
         domain=S,target_type=S,source_group=S)
USE=row(logical_path=seq(I,'max_nodes'),kind=S,node=I,receipt_ordinal=I,fact_index=I)
DECL=row(key=S,head=S,path=seq(S,'max_law_metadata'),guard=opt(PAIR),
         fit_source_groups=seq(S,'max_law_metadata'),fit_versions=seq(PAIR,'max_law_metadata'))
# The selected semantic payload excludes cue from JSON, the wire contains
# exact raw cue bytes immediately following magic.
HEAD=tup(SNAP,CAT,QUERY,S,S,S,I,I,seq(ALT,'max_alternatives'),I,
         seq(NODE,'max_nodes'),seq(FACT,'max_receipts'),seq(USE,'max_leaf_uses'))
TAIL=seq(PAIR,'max_missing_guards')

@dataclass(frozen=True,slots=True)
class CompactWitnessOutline:
    wire:bytes
    seal:str
    sealed_payload_bytes:int
    closure_work:int
    expansion_work:int
    selected_witness_work:int
    export_work:int
    version:str='goa.transitive-witness-outline.compact.v2'
    complete_current_closure:bool=True
    selected_witness_replayed:bool=True
    cue_syntax_only:bool=True
    logical_order_only:bool=True
    empirical_law_authority:bool=False
    hkb_support_qualified:bool=False
    source_authenticated:bool=False
    current_native_cut_authenticated:bool=False
    candidate_mapping_verified:bool=False
    production_association_permitted:bool=False
    execution_permitted:bool=False
    write_permitted:bool=False

@dataclass(frozen=True,slots=True)
class CompactOutlineAttempt:
    status:str
    reason:str
    outline:CompactWitnessOutline|None
    closure_work:int
    expansion_work:int
    selected_witness_work:int
    export_work:int
    unreceipted_phase_grant:int
    work:int
    execution_permitted:bool=False
    write_permitted:bool=False

@dataclass(frozen=True,slots=True)
class CompactDecode:
    ok:bool
    reason:str
    semantic_payload:tuple|None
    work:int
    execution_permitted:bool=False
    source_authenticated:bool=False

@dataclass(frozen=True,slots=True)
class CompactCheck:
    ok:bool
    reason:str
    work:int
    decoded_work:int
    reissued_work:int
    semantic_comparison_work:int=0
    execution_permitted:bool=False

def _checktext(x):
    _exact(type(x)is str and 0<len(x)<=MAX_TEXT,'compact_text_type_or_length')
    raw=x.encode('utf8')
    _exact(len(raw)<=MAX_TEXT and '\0' not in x,'compact_text_bytes')
    return len(raw)

def _table_limit(o):
    # Explicit bound independent of untrusted declared table size.
    return min(MAX_TEXT_TABLE,max(32,o.max_payload_bytes))

class _Codec:
    def __init__(self,m,o,table=None):
        self.m=m;self.o=o;self.table=[] if table is None else table
        self.index={};self.seen=0;self.dec=table is not None
        if self.dec:
            _exact(type(table)is list and len(table)<=_table_limit(o),'compact_text_table_size')
            for i,t in enumerate(table):
                n=_checktext(t);m.charge(1+n)
                _exact(t not in self.index,'compact_duplicate_text')
                self.index[t]=i
    def text(self,x):
        self.m.charge()
        if self.dec:
            _exact(type(x)is int and 0<=x<len(self.table),'compact_text_reference')
            if x>=self.seen:
                _exact(x==self.seen,'compact_noncanonical_text_order')
                self.seen+=1
            return self.table[x]
        _exact(type(x)is str,'compact_text_type')
        i=self.index.get(x)
        if i is None:
            n=_checktext(x);self.m.charge(n)
            _exact(len(self.table)<_table_limit(self.o),'compact_text_table_size')
            i=len(self.table);self.table.append(x);self.index[x]=i
        return i
    def walk(self,spec,x):
        if spec==S:return self.text(x)
        self.m.charge()
        if spec==I:
            _exact(type(x)is int and -MAX_INT<=x<=MAX_INT,'compact_integer')
            return x
        if spec==B:
            _exact(type(x)is bool,'compact_boolean')
            return x
        which=spec[0]
        if which==O:return None if x is None else self.walk(spec[1],x)
        if which=='seq':
            _exact(type(x)is (list if self.dec else tuple) and len(x)<=getattr(self.o,spec[2]),'compact_sequence_size')
            a=[self.walk(spec[1],y) for y in x]
            return tuple(a) if self.dec else a
        if which=='tuple':
            fields=spec[1]
            _exact(type(x)is (list if self.dec else tuple) and len(x)==len(fields),'compact_tuple_shape')
            a=[self.walk(t,y) for t,y in zip(fields,x,strict=True)]
            return tuple(a) if self.dec else a
        if which=='row':
            fields=spec[1]
            if self.dec:
                _exact(type(x)is list and len(x)==len(fields),'compact_row_shape')
                return {k:self.walk(t,y) for (k,t),y in zip(fields,x,strict=True)}
            _exact(type(x)is dict and tuple(x)==tuple(k for k,_ in fields),'compact_typed_field_order')
            return [self.walk(t,x[k]) for k,t in fields]
        raise _Refuse('unknown_compact_schema')
def _lawcount(d):return len(d['path'])+len(d['fit_source_groups'])+len(d['fit_versions'])

def _encode(payload,cue,m,o):
    # Common internal typed builder supplied literal cue hex already. Do not
    # repeat a full hex conversion; verifier compares its independent decode.
    _exact(type(payload)is tuple and len(payload)==17 and payload[0]==VERSION and type(payload[3]) is str and len(payload[3])==1024,'compact_source_payload_shape')
    codec=_Codec(m,o)
    head=codec.walk(HEAD,payload[1:3]+payload[4:15])
    declarations=[];decl_index={};lawuses=[];count=0;lawmeta=0
    for law in payload[15]:
        m.charge(3)
        _exact(type(law)is dict and tuple(law)==('node','key','head','path','guard','fit_source_groups','fit_versions','rank'),'compact_law_shape')
        d={k:law[k] for k,_ in DECL[1]}
        lawmeta+=_lawcount(d);_exact(lawmeta<=o.max_law_metadata,'compact_law_metadata')
        # Exact immutable typed declaration (node/rank remain per occurrence).
        key=tuple(d.values());i=decl_index.get(key)
        if i is None:
            i=len(declarations);_exact(i<o.max_nodes,'compact_declaration_count')
            decl_index[key]=i;declarations.append(codec.walk(DECL,d))
        lawuses.append([codec.walk(I,law['node']),i,codec.walk(I,law['rank'])])
        count+=1;_exact(count<=o.max_nodes,'compact_law_use_cap')
    tail=codec.walk(TAIL,payload[16])
    body=(codec.table,head,declarations,lawuses,tail)
    prefix=MAGIC+cue
    m.charge(len(prefix))
    _exact(len(prefix)<=o.max_payload_bytes,'compact_payload_byte_limit')
    out=bytearray(prefix);h=sha256(prefix)
    enc=json.JSONEncoder(ensure_ascii=False,allow_nan=False,separators=(',',':'))
    for part in enc.iterencode(body):
        raw=part.encode('utf8');m.charge(1+len(raw))
        if len(raw)>o.max_payload_bytes-len(out):raise _Cap('compact_payload_byte_limit')
        out.extend(raw);h.update(raw)
    return bytes(out),h.hexdigest()

def _parseint(s):
    if len(s)>11:raise ValueError('compact_integer_token')
    v=int(s)
    if not -MAX_INT<=v<=MAX_INT:raise ValueError('compact_integer_token')
    return v
def _badtoken(s):raise ValueError('compact_token')

def _decode(wire,m,o):
    _exact(type(wire)is bytes and len(MAGIC)+512<len(wire)<=o.max_payload_bytes,'compact_wire_bytes')
    m.charge(len(wire)) # precharge bounded bytes before parsing
    _exact(wire.startswith(MAGIC),'compact_magic')
    cue=wire[len(MAGIC):len(MAGIC)+512];_validate_cue(cue)
    body=json.loads(wire[len(MAGIC)+512:].decode('utf8'),parse_int=_parseint,parse_float=_badtoken,parse_constant=_badtoken)
    _exact(type(body)is list and len(body)==5,'compact_body_shape')
    table,head,declarations,lawuses,tail=body
    c=_Codec(m,o,table)
    h=c.walk(HEAD,head)
    _exact(type(declarations)is list and len(declarations)<=o.max_nodes and type(lawuses)is list and len(lawuses)<=o.max_nodes,'compact_law_inventory')
    ds=[];keys=set();ls=[];lawmeta=0
    for u in lawuses:
        m.charge(3)
        _exact(type(u)is list and len(u)==3,'compact_law_use')
        node,i,rank=u;_exact(type(i)is int and 0<=i<len(declarations),'compact_declaration_reference')
        if i>=len(ds):
            _exact(i==len(ds),'compact_noncanonical_declaration_order')
            d=c.walk(DECL,declarations[i]);key=tuple(d.values())
            _exact(key not in keys,'compact_duplicate_declaration')
            keys.add(key);ds.append(d)
        d=ds[i];lawmeta+=_lawcount(d)
        _exact(lawmeta<=o.max_law_metadata,'compact_law_metadata')
        ls.append({'node':c.walk(I,node),**d,'rank':c.walk(I,rank)})
    t=c.walk(TAIL,tail)
    _exact(c.seen==len(table) and len(ds)==len(declarations),'compact_unused_inventory')
    # Body/reference type validation is not epistemic qualification. Exact
    # semantic shape and values are checked by fresh current reissue.
    payload=(VERSION,h[0],h[1],cue.hex(),*h[2:],tuple(ls),t)
    _structural(payload,m,o)
    return payload

def _structural(p,m,o):
    """Independent bounded syntax/reference/ordered occurrence checks.
    Current proof/source truth is STILL not established by this decoder.
    """
    _,snap,cat,_,q,st,selected,sel_st,rank,rank_bound,alts,root,nodes,facts,uses,laws,missing=p
    m.charge(1+len(alts)+len(nodes)+len(facts)+len(uses)+len(laws))
    _exact(all(snap[k]==cat[k] for k in snap) and q['object'] is None and st in ('fact','conditional_derived')
            and sel_st in ('observed','conditional_law') and 0<=rank<=rank_bound,'compact_header_semantics')
    aid=set();match=[]
    for a in alts:
        _exact(a['object'] not in aid and a['status'] in ('observed','conditional_law') and a['rank_bound']>=0,'compact_alternative_inventory')
        aid.add(a['object'])
        if a['object']==selected:match.append(a)
    _exact(len(match)==1 and (match[0]['status'],match[0]['rank_bound'])==(sel_st,rank_bound)
            and len(nodes)>0 and root==len(nodes)-1 and bool(uses),'compact_selected_inventory')
    ids=set();used_fact=set();roles={}
    for f in facts:
        fp=f['fact'];key=fp['predicate'];role=(f['domain'],f['target_type'],fp['functional'])
        _exact(fp['id'] not in ids and fp['source']==f['source_group'] and fp['context']==snap['context']
                and fp['version']==snap['generation'] and fp['scope_version']==snap['scope_version']
                and fp['status']=='observation' and fp['polarity']==1 and roles.get(key,role)==role,'compact_fact_inventory')
        ids.add(fp['id']);roles[key]=role
    bynode={}
    for law in laws:
        i=law['node'];_exact(0<=i<len(nodes) and i not in bynode,'compact_law_node_reference');bynode[i]=law
    for i,n in enumerate(nodes):
        m.charge(1+len(n['children'])+len(n['receipt_indices']))
        c=n['claim'];children=n['children'];guard=n['guard'];ri=n['receipt_indices']
        _exact(n['id']==i and n['rank']>=0 and all(0<=x<i for x in children)
                and (guard is None or 0<=guard<i),'compact_node_reference')
        if n['kind']=='observed':
            _exact(n['rank']==0 and not children and guard is None and n['law'] is None and i not in bynode
                    and bool(ri) and len(ri)==len(set(ri)),'compact_observed_node')
            for ix in ri:
                _exact(0<=ix<len(facts),'compact_fact_reference')
                f=facts[ix]['fact'];_exact(all(f[k]==c[k] for k in c),'compact_fact_claim_mismatch')
                used_fact.add(ix)
        else:
            _exact(n['kind']=='conditional_law' and not ri and n['rank']>0 and i in bynode,'compact_conditional_node')
            l=bynode[i]
            _exact(l['key']==n['law'] and l['rank']==n['rank'] and l['head']==c['predicate']
                    and bool(children) and len(children)==len(l['path']),'compact_law_node_mismatch')
            x=c['subject']
            for j,k in enumerate(children):
                ch=nodes[k]['claim']
                _exact(ch['subject']==x and ch['predicate']==l['path'][j] and nodes[k]['rank']<n['rank'],'compact_typed_chain')
                x=ch['object']
            _exact(x==c['object'] and (guard is None)==(l['guard'] is None),'compact_chain_or_guard')
            if guard is not None:
                g=nodes[guard]['claim']
                _exact(nodes[guard]['kind']=='observed' and g['subject']==c['subject']
                        and (g['predicate'],g['object'])==l['guard'],'compact_guard_claim')
    n=nodes[root]
    _exact(n['claim']=={'subject':q['subject'],'predicate':q['predicate'],'object':selected} and
            n['rank']==rank and (n['kind']=='observed')==(sel_st=='observed')
            and used_fact==set(range(len(facts))),'compact_root_or_unused_fact')
    # Replay every ordered use independently, without a new path inventory.
    todo=[(root,(),'root_observed')];seen=set();at=0
    while todo:
        i,path,kind=todo.pop();m.charge(1+len(path))
        _exact(len(path)<=o.max_nodes,'compact_path_cap')
        seen.add(i);n=nodes[i]
        if n['kind']=='observed':
            for j,k in enumerate(n['receipt_indices']):
                m.charge(1+len(path));_exact(at<len(uses),'compact_missing_occurrence')
                _exact(uses[at]=={'logical_path':path,'kind':kind,'node':i,'receipt_ordinal':j,'fact_index':k},'compact_occurrence_order')
                at+=1
        else:
            m.charge(len(n['children'])+int(n['guard'] is not None))
            if n['guard'] is not None:todo.append((n['guard'],path+(-1,),'guard'))
            for j,k in reversed(tuple(enumerate(n['children']))):todo.append((k,path+(j,),'premise'))
    _exact(at==len(uses) and len(seen)==len(nodes),'compact_unused_node_or_occurrence')


def decode_compact_outline(wire,*,total_work_units,outline_budget=OutlineBudget()):
    if type(total_work_units)is not int or not 0<=total_work_units<=MAX_WORK or type(outline_budget)is not OutlineBudget:
        raise ValueError('explicit bounded compact decode caps required')
    m=_Meter(total_work_units)
    try:
        p=_decode(wire,m,outline_budget)
        return CompactDecode(True,'syntax_only_no_authority',p,m.work)
    except (_Cap,_Refuse,ValueError,TypeError,KeyError,AttributeError,IndexError,AssertionError,UnicodeError,RecursionError,OverflowError) as e:
        return CompactDecode(False,str(e)[:MAX_TEXT],None,m.work)

def build_compact_outline(binding,world,pin,query,laws,result,*,expected_world,selected_object,input64,total_work_units,
        budget=RecursiveBudget(),catalog_budget=CatalogBudget(),outline_budget=OutlineBudget()):
    return _build_transitive_outline(binding,world,pin,query,laws,result,expected_world=expected_world,
        selected_object=selected_object,input64=input64,total_work_units=total_work_units,budget=budget,
        catalog_budget=catalog_budget,outline_budget=outline_budget,_compact=True)

def _semantic_equal(a,b,m,seen=None):
    # Both trees are schema-qualified: current source payload vs independent
    # compact decoder. Exact recursive comparison, with logical character,
    # key/reference and scalar charge before comparisons. No serialization
    # of the verbose representation on the compact path.
    if seen is None:seen=set()
    m.charge()
    if type(a)is not type(b):return False
    if type(a)is str:
        # Exact equality proved once per pair of immutable string objects;
        # both complete payloads remain strongly held for this one call.
        # This is local comparison interning, not a content/authority cache.
        if a is b:return True
        key=(id(a),id(b))
        if key in seen:return True
        m.charge(1+max(len(a),len(b)))
        if a!=b:return False
        seen.add(key);return True
    if type(a)is tuple:
        if len(a)!=len(b):return False
        return all(_semantic_equal(x,y,m,seen) for x,y in zip(a,b,strict=True))
    if type(a)is dict:
        if len(a)!=len(b):return False
        m.charge(len(a));return tuple(a)==tuple(b) and all(_semantic_equal(a[k],b[k],m,seen) for k in a)
    return type(a) in (int,bool,type(None)) and a==b

def verify_compact_outline(binding,world,pin,query,laws,result,outline,*,expected_world,selected_object,input64,total_work_units,
        budget=RecursiveBudget(),catalog_budget=CatalogBudget(),outline_budget=OutlineBudget()):
    """Independent bounded decode plus exact current deterministic reissue.

    Independently decoded full semantic payload must equal fresh current
    source payload, and canonical compact wire/receipt bytes must match.
    No detached bytes alone admitted, never a stock read/association authority.
    """
    if type(total_work_units)is not int or not 0<=total_work_units<=MAX_WORK or type(outline_budget)is not OutlineBudget:
        raise ValueError('explicit bounded compact check caps required')
    if (type(outline)is not CompactWitnessOutline or any(type(getattr(outline,k))is not bool or getattr(outline,k) is not v
            for k,v in (('complete_current_closure',True),('selected_witness_replayed',True),('cue_syntax_only',True),('logical_order_only',True),
            ('empirical_law_authority',False),('hkb_support_qualified',False),('source_authenticated',False),('current_native_cut_authenticated',False),
            ('candidate_mapping_verified',False),('production_association_permitted',False),('execution_permitted',False),('write_permitted',False)))
            or type(outline.version)is not str or outline.version!='goa.transitive-witness-outline.compact.v2'
            or any(type(x)is not int or x<0 for x in (outline.sealed_payload_bytes,outline.closure_work,outline.expansion_work,outline.selected_witness_work,outline.export_work))
            or type(outline.wire)is not bytes or outline.sealed_payload_bytes!=len(outline.wire) or
            len(outline.wire)>outline_budget.max_payload_bytes or type(outline.seal)is not str or len(outline.seal)!=64):
        return CompactCheck(False,'wrong_compact_outline_shape',0,0,0)
    d=decode_compact_outline(outline.wire,total_work_units=total_work_units,outline_budget=outline_budget)
    if not d.ok:return CompactCheck(False,d.reason,d.work,d.work,0)
    a,payload=_build_transitive_outline(binding,world,pin,query,laws,result,expected_world=expected_world,selected_object=selected_object,
        input64=input64,total_work_units=total_work_units-d.work,budget=budget,catalog_budget=catalog_budget,outline_budget=outline_budget,
        _compact=True,_include_payload=True)
    if a.outline is None:return CompactCheck(False,a.reason,d.work+a.work,d.work,a.work)
    m=_Meter(total_work_units-d.work-a.work)
    try:
        # Distinct exact canonical semantic check, not merely common-codec
        # wire equivalence. Does not alter reissued build/receipt work.
        if not _semantic_equal(d.semantic_payload,payload,m):
            return CompactCheck(False,'current_compact_semantic_mismatch',d.work+a.work+m.work,d.work,a.work,m.work)
    except _Cap:
        return CompactCheck(False,'compact_semantic_comparison_work_budget',d.work+a.work+m.work,d.work,a.work,m.work)
    semwork=m.work
    quote=len(a.outline.wire)+64
    if quote>m.remaining:return CompactCheck(False,'compact_equality_work_budget',d.work+a.work+semwork,d.work,a.work,semwork)
    ok=a.outline==outline and _valid_current(binding,world,expected_world,pin)
    return CompactCheck(ok,'exact_current_compact_outline_reissued' if ok else 'current_compact_outline_mismatch',
                        d.work+a.work+semwork+quote,d.work,a.work,semwork)
