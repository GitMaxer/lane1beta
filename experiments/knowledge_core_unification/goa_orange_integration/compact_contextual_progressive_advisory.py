"""Lossless standalone N59 transport, with all shared bytes in one wire.

Explicit local index lists preserve each plan's original declaration/source
order. First-use interning is deterministic; it never infers source identity
from a role, score, label, equal cue, or equal coordinates. This is purely a
wire representation. A fresh current HKB reissue remains mandatory.
"""
from dataclasses import dataclass,field
from hashlib import sha256
from ..hkb.contract import encode,decode
from .contextual_progressive_advisory import VERSION as FULL_VERSION,_MAX_WIRE,ContextualProgressiveAdvisory,issue_contextual_progressive_advisory

VERSION='goa.compact-contextual-progressive-advisory.v1'
_TABLES=('declaration','source','dependency','policy','plan_refs','model','calibration')
_OUTER={'version','status','namespace','requested_engine','max_reads','contexts','source_sharing',
        'actual_source_calls','actual_source_bytes','standalone_equivalent_source_calls','standalone_equivalent_source_bytes',
        'standalone_equivalent_basis','standalone_plan_source_calls','standalone_plan_source_bytes',
        'source_authenticated','exchangeability_verified','factual_match_verified','execution_permitted'}
_CONTEXT={'key','status','requested_calibration','requested_model','standalone_equivalent_source_calls',
          'standalone_equivalent_source_bytes','actual_new_source_calls','actual_new_source_bytes','residual_ranks_recomputed','plans'}
_PLAN={'declared','receipt','residual_and_plan_dependencies','actual_new_source_calls','actual_new_source_bytes'}
_DECL={'query_group','policy','declared_queries','declared_plan_refs','raw_packet_shas','requested_candidate_order'}
_RECEIPT={'version','namespace','status','query_group','policy','actual_source_engine','declared_queries','declared_plan_refs',
          'model','calibration','source_proofs','ranking','projection','standalone_equivalent_source_calls','standalone_equivalent_source_bytes',
          'native','source_authenticated','exchangeability_verified','factual_match_verified','execution_permitted'}
_SHARED_DECL=('policy','declared_queries','declared_plan_refs')
_CAP=16384
_MAX_REFS=262144

def _req(test,msg):
    if not test:raise ValueError(msg)

def _sha(v):return type(v)is str and len(v)==64 and all(c in '0123456789abcdef'for c in v)
def _exact_dict(v,keys):return type(v)is dict and v.keys()==keys

def _document(wire,version):
    _req(type(wire)is bytes and 1<=len(wire)<=_MAX_WIRE,'bounded contextual transport input')
    try:d=decode(wire,_MAX_WIRE)
    except (ValueError,TypeError,UnicodeError,RecursionError)as e:raise ValueError('invalid contextual transport JSON') from e
    _req(type(d)is dict and d.get('version')==version,'explicit contextual transport version')
    try:canonical=encode(d)
    except (ValueError,TypeError,UnicodeError,RecursionError)as e:raise ValueError('invalid canonical contextual transport JSON') from e
    _req(canonical==wire,'noncanonical contextual transport')
    return d

def _shape(doc,compressed):
    _req(_exact_dict(doc,_OUTER-{'version'} if compressed else _OUTER),'exact contextual outer schema')
    _req(type(doc['contexts'])is list and 1<=len(doc['contexts'])<=8,'bounded contextual transport contexts')
    total=0
    for c in doc['contexts']:
        _req(_exact_dict(c,_CONTEXT)and type(c['key'])is str and 1<=len(c['key'])<=256 and type(c['plans'])is list and 1<=len(c['plans'])<=64,'bounded contextual transport context')
        total+=len(c['plans']);_req(total<=64,'bounded contextual transport plans')
        for p in c['plans']:
            _req(_exact_dict(p,_PLAN)and _exact_dict(p['declared'],_DECL),'exact contextual transport plan/declaration')
            r=p['receipt']
            _req(r is None or _exact_dict(r,_RECEIPT-set(_SHARED_DECL)if compressed else _RECEIPT),'exact contextual nested receipt')
    _req(len({c['key']for c in doc['contexts']})==len(doc['contexts']),'duplicate contextual transport key')

def _check_value(kind,v):
    if kind=='dependency':return type(v)is list and len(v)==2 and all(_sha(w)for w in v)
    return type(v)is dict

@dataclass(frozen=True)
class CompactContextualProgressiveAdvisory:
    status:str
    wire:bytes
    full_wire_sha:str
    full_wire_bytes:int
    shared_table_bytes:int
    external_geometry_only:bool=field(default=True,init=False)
    source_authenticated:bool=field(default=False,init=False)
    execution_permitted:bool=field(default=False,init=False)

def pack_contextual_progressive_advisory(full_wire):
    """Pure wire compression. Does not verify fact, source or observer."""
    return _pack_document(full_wire,_document(full_wire,FULL_VERSION))

def _pack_issued(full):
    # Private actual N59 producer seam: no public API accepts this issued
    # object or parsed document. Its bytes were just produced by canonical
    # encode(), so no redundant full canonical re-encoding is needed here.
    _req(type(full)is ContextualProgressiveAdvisory,'exact internally issued contextual advisory')
    doc=decode(full.wire,_MAX_WIRE)
    _req(type(doc)is dict and doc.get('version')==FULL_VERSION,'internally issued contextual advisory version')
    return _pack_document(full.wire,doc),doc

def _pack_document(full_wire,doc):
    return _pack_document_with_identity(doc,sha256(full_wire).hexdigest(),len(full_wire))

def _pack_document_with_identity(doc,full_sha,full_bytes,*,_known_shared=False):
    # Private actual structured emission may stream the opaque full identity
    # without retaining duplicate canonical JSON. Public pack still validates
    # the complete caller-provided full wire before entering this seam.
    _req(_sha(full_sha)and type(full_bytes)is int and 1<=full_bytes<=_MAX_WIRE,'bounded exact full contextual identity')
    _shape(doc,False)
    # Copy only the shell being rewritten. The untouched independently
    # issued full document is reused by the live observer for N55 replay.
    d=dict(doc);contexts=[];d['contexts']=contexts
    tables={k:[]for k in _TABLES};seen={k:{}for k in _TABLES};identities={k:{}for k in _TABLES}if _known_shared else None;n_refs=0
    def intern(k,v):
        nonlocal n_refs
        _req(_check_value(k,v),'invalid contextual shared table entry')
        n_refs+=1;_req(n_refs<=_MAX_REFS,'bounded contextual shared references')
        found=identities[k].get(id(v))if identities is not None else None
        if found is not None and found[0]is v:return found[1]
        raw=encode(v);index=seen[k].get(raw)
        if index is None:
            index=len(tables[k]);_req(index<_CAP,'bounded contextual shared table')
            seen[k][raw]=index;tables[k].append(v)
        if identities is not None:identities[k][id(v)]=(v,index)
        return index
    def many(k,vs):
        _req(type(vs)is list and len(vs)<=4096,'bounded contextual plan shared list')
        return [intern(k,v)for v in vs]
    for original_c in doc['contexts']:
        c=dict(original_c);plans=[];c['plans']=plans;contexts.append(c)
        for original_p in original_c['plans']:
            p=dict(original_p);plans.append(p)
            decl=dict(original_p['declared']);p['declared']=decl
            r=None if original_p['receipt']is None else dict(original_p['receipt']);p['receipt']=r
            if r is not None:
                # The N59 repeated declaration is exactly the same bytes,
                # not an inferred equivalent alias or alternate orientation.
                for k in _SHARED_DECL:
                    _req((_known_shared and r[k]is decl[k])or encode(r[k])==encode(decl[k]),'nested contextual declaration mismatch')
                    del r[k]
            decl['declared_queries']=many('declaration',decl['declared_queries'])
            decl['policy']=intern('policy',decl['policy'])
            decl['declared_plan_refs']=intern('plan_refs',decl['declared_plan_refs'])
            p['residual_and_plan_dependencies']=many('dependency',p['residual_and_plan_dependencies'])
            if r is not None:
                r['source_proofs']=many('source',r['source_proofs'])
                for k in ('model','calibration'):
                    if r[k]is not None:r[k]=intern(k,r[k])
    del d['version'];table_bytes=len(encode(tables))
    packet=dict(version=VERSION,full_wire_sha=full_sha,full_wire_bytes=full_bytes,
        shared_table_bytes=table_bytes,shared=tables,batch=d)
    wire=encode(packet);_req(len(wire)<=_MAX_WIRE,'bounded compact contextual advisory bytes')
    return CompactContextualProgressiveAdvisory(d['status'],wire,full_sha,full_bytes,table_bytes)

def unpack_contextual_progressive_advisory(wire):
    """Pure exact reconstruction; all shared inputs included in this wire.

    Refuses noncanonical tables/index order, unused entries, over-expansion,
    altered headers or inconsistent full digest. A self-consistent forged
    packet can still reconstruct; only actual current reissue qualifies it.
    """
    full,_=_unpack_with_paid_bytes(wire)
    return full

def _unpack_with_paid_bytes(wire):
    packet=_document(wire,VERSION)
    _req(_exact_dict(packet,{'version','full_wire_sha','full_wire_bytes','shared_table_bytes','shared','batch'})and
        _sha(packet['full_wire_sha'])and type(packet['full_wire_bytes'])is int and 1<=packet['full_wire_bytes']<=_MAX_WIRE and
        type(packet['shared_table_bytes'])is int and 1<=packet['shared_table_bytes']<=_MAX_WIRE,'exact compact contextual transport header')
    tables=packet['shared'];d=packet['batch']
    _req(_exact_dict(tables,set(_TABLES))and len(encode(tables))==packet['shared_table_bytes'],'invalid paid shared contextual table bytes')
    _shape(d,True)
    sizes={};used={};next_index={};count=0;charge=0
    for k in _TABLES:
        vs=tables[k];_req(type(vs)is list and len(vs)<=_CAP,'bounded shared contextual table')
        _req(all(_check_value(k,v)for v in vs),'invalid shared contextual table entry')
        enc=[encode(v)for v in vs];_req(len(set(enc))==len(enc),'duplicate shared contextual table entry')
        sizes[k]=tuple(len(v)for v in enc);used[k]=set();next_index[k]=0
    def one(k,i,mult=1):
        nonlocal count,charge
        _req(type(i)is int and 0<=i<len(tables[k]),'invalid contextual shared index')
        if i not in used[k]:
            _req(i==next_index[k],'noncanonical contextual shared first-use order')
            next_index[k]+=1;used[k].add(i)
        count+=mult;charge+=mult*sizes[k][i]
        _req(count<=_MAX_REFS*2 and charge<=packet['full_wire_bytes'],'bounded contextual shared expansion')
        return tables[k][i]
    def many(k,ids,mult=1):
        _req(type(ids)is list and len(ids)<=4096,'bounded compact contextual plan refs')
        return [one(k,i,mult)for i in ids]
    for c in d['contexts']:
        for p in c['plans']:
            decl=p['declared'];r=p['receipt'];mult=2 if r is not None else 1
            decl['declared_queries']=many('declaration',decl['declared_queries'],mult)
            decl['policy']=one('policy',decl['policy'],mult)
            decl['declared_plan_refs']=one('plan_refs',decl['declared_plan_refs'],mult)
            p['residual_and_plan_dependencies']=many('dependency',p['residual_and_plan_dependencies'])
            if r is not None:
                for k in _SHARED_DECL:r[k]=decl[k]
                r['source_proofs']=many('source',r['source_proofs'])
                for k in ('model','calibration'):
                    if r[k]is not None:r[k]=one(k,r[k])
    _req(all(next_index[k]==len(tables[k])for k in _TABLES),'unused contextual shared table entry')
    d['version']=FULL_VERSION;full=encode(d)
    _req(len(full)==packet['full_wire_bytes'] and sha256(full).hexdigest()==packet['full_wire_sha'],'contextual full reconstruction digest mismatch')
    return full,packet['shared_table_bytes']

def issue_compact_contextual_progressive_advisory(body,*,contexts,engine='multi',max_reads=4096):
    full=issue_contextual_progressive_advisory(body,contexts=contexts,engine=engine,max_reads=max_reads)
    compact,_=_pack_issued(full)
    return compact
