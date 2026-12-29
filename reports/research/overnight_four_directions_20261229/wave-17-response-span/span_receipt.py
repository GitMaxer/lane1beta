"""Literal byte-span observation, deliberately not a source/response vote index."""
from collections import Counter
from layout import raw,exact
from literal_ledger import snapshot,row_fingerprint

def boundaries(vocab,ids,eos):
    if not ids or ids[-1]!=eos or eos in ids[:-1]:raise ValueError('explicit single terminal EOS required')
    pos=0;out=[]
    for i,t in enumerate(ids):
        b=b'' if t==eos else raw(vocab,[t]);out.append(dict(pos=i,token=t,start=pos,end=pos+len(b),piece_hex=b.hex(),terminal=t==eos));pos+=len(b)
    return out

def canonicalize(vocab,ids,eos):
    bounds=boundaries(vocab,[*ids,eos],eos);b=bytes.fromhex(''.join(x['piece_hex'] for x in bounds))
    out=exact(b.decode('utf-8','strict'))
    if raw(vocab,out)!=b:raise ValueError('canonicalization lost bytes')
    return out

def verify_positions(vocab,targets,eos,records):
    """Verify native teacher interval receipts. Never create an interior state."""
    bounds=boundaries(vocab,targets,eos)
    if len(records)!=len(bounds):raise ValueError('incomplete observed intervals')
    last=None;out=[];pair_id=records[0]['receipt'].get('pair_id')
    if not isinstance(pair_id,str) or not pair_id:raise ValueError('missing native pair identity')
    for b,r in zip(bounds,records):
        k=b['pos'];rec=r['receipt']
        if rec['target_position']!=k or rec['target_token_id']!=b['token'] or rec['prefix_ids']!=targets[:k] or r['prefix']!=targets[:k]:raise ValueError('target/prefix mismatch')
        if type(r['before']) is not int or type(r['after']) is not int or r['after']<=r['before'] or (last is not None and r['before']!=last):raise ValueError('noncontiguous native clock')
        if rec.get('pair_id')!=pair_id:raise ValueError('mixed native pair identities')
        if r.get('state',{}).get('tick')!=r['before'] or r.get('after_state',{}).get('tick')!=r['after']:raise ValueError('state-clock disagreement')
        if type(r['terminal']) is not bool or type(r['accepted']) is not bool or r['terminal']!=b['terminal'] or (r['accepted'] and not b['terminal']):raise ValueError('invalid terminal event')
        out.append(dict(b,**r));last=r['after']
    return out

def relation(vocab,targets,prefix,eos):
    """Classify literal prefix separately from exact native BPE prefix."""
    bounds=boundaries(vocab,targets,eos);target=raw(vocab,targets[:-1])
    if eos in prefix:return dict(status='already_terminal',offset=None,native_exact=False)
    b=raw(vocab,prefix);n=len(b)
    if not target.startswith(b):return dict(status='different_bytes',offset=n,native_exact=False)
    ords=[x['pos'] for x in bounds if x['start']==n]
    exact_prefix=targets[:len(prefix)]==prefix and len(prefix)<len(targets)
    if not ords:return dict(status='interior_unobserved_boundary',offset=n,native_exact=False)
    assert len(ords)==1
    p=ords[0]
    return dict(status='exact_native_prefix' if exact_prefix else 'literal_boundary_different_segmentation',offset=n,native_exact=exact_prefix,reference_pos=p,at_end=(n==len(target)))

def joint_boundaries(vocab,targets_a,targets_b,eos):
    a=boundaries(vocab,targets_a,eos);b=boundaries(vocab,targets_b,eos)
    if raw(vocab,targets_a[:-1])!=raw(vocab,targets_b[:-1]):raise ValueError('not identical byte paths')
    aa={x['start']:x['pos'] for x in a};bb={x['start']:x['pos'] for x in b}
    return [(n,aa[n],bb[n]) for n in sorted(aa.keys()&bb.keys())]

def role_boundaries(bounds,cut):
    """A true token interval may cross logical role cut; no role credit split."""
    return dict(observed=any(x['start']==cut for x in bounds),crossing=[x['pos'] for x in bounds if x['start']<cut<x['end']])

def inspect_own_prefix(h,vocab,eid,fingerprint,query_prefix,eos,rows):
    """Requires independently admitted live source owner. No owner lookup, no vote generation."""
    try:live,_=snapshot(h)
    except (ValueError,TypeError,KeyError,IndexError):return dict(status='stale_namespace')
    if eid not in live:return dict(status='missing_owner')
    i,ep=live[eid];targets=ep[5]['target_ids']
    if row_fingerprint(ep)!=fingerprint or not h.check_language_owner_addresses([(i,ep,eid)])[i]:return dict(status='stale_owner')
    rel=relation(vocab,targets,list(query_prefix),eos)
    if not rel['native_exact']:return rel
    try:cert=verify_positions(vocab,targets,eos,rows)
    except (KeyError,TypeError,ValueError):return dict(status='invalid_observation')
    terminal=cert[-1]
    if not terminal['accepted'] or terminal['receipt']!=ep[5].get('learning_receipt'):return dict(status='not_admitted_observation')
    p=rel['reference_pos'];return dict(rel,observed_position=p,clock_interval=[cert[p]['before'],cert[p]['after']])

def multiplicity(rows):
    """Count distinct owners, never collapse same bytes to answer or owner."""
    return Counter({k:len(v) for k,v in _groups(rows).items()})
def _groups(rows):
    g={}
    for r in rows:
        if r['accepted']:g.setdefault((r['source'],r['bytes_hex']),set()).add(r['eid'])
    return g

def prepare_complete_pair(vocab,pair,eos,expected_bytes,*,fresh_dataset=False):
    """Explicit preparation of an unaddressed complete NEW record only.

    Never migrate historical owners, checkpoints, addressed windows or an
    incomplete UTF-8 prefix. The caller attests original corpus bytes.
    """
    from dataclasses import replace
    import hashlib
    if fresh_dataset is not True:raise ValueError('explicit fresh dataset opt-in required')
    if pair.is_continuation or not pair.is_final or pair.event_address is not None:raise ValueError('addressed or partial window cannot be retokenized')
    if type(expected_bytes) is not bytes or not expected_bytes:raise ValueError('independent source bytes required')
    old=list(pair.response_ids)
    if raw(vocab,old)!=expected_bytes:raise ValueError('literal content mismatch')
    new=canonicalize(vocab,old,eos)
    if not new or eos in new:raise ValueError('invalid canonical content')
    prepared=replace(pair,stimulus_ids=list(pair.stimulus_ids),response_ids=new)
    receipt=dict(source_dataset=pair.source_dataset,source_ids=list(pair.stimulus_ids),old_ids=old,new_ids=new,byte_sha256=hashlib.sha256(expected_bytes).hexdigest(),old_content_tokens=len(old),new_content_tokens=len(new),terminal_eos=eos,complete_new_record=True)
    return prepared,receipt

def observed_role_span(vocab,targets,eos,records,start,end):
    """Only a complete observed byte interval may be attributed to a declared span.
    No semantic inference, extra update or additional vote; EOS is not role bytes.
    """
    cert=verify_positions(vocab,targets,eos,records)
    if type(start) is not int or type(end) is not int or not 0<=start<end<=cert[-1]['start']:raise ValueError('invalid declared role span')
    boundary={x['start'] for x in cert}
    if start not in boundary or end not in boundary:return dict(status='crosses_unobserved_boundary',start=start,end=end,intervals=[])
    selected=[x for x in cert if not x['terminal'] and start<=x['start']<x['end']<=end]
    if not selected or selected[0]['start']!=start or selected[-1]['end']!=end:raise ValueError('incomplete observed span')
    return dict(status='observed_complete_intervals',start=start,end=end,intervals=[dict(pos=x['pos'],token=x['token'],before=x['before'],after=x['after']) for x in selected])

def completion_receipt(vocab,expected_bytes,result,eos,physical_ticks,max_tokens):
    """Independent exact bytes on native committed decision trace, not display text.

    This complements (does not replace) the native short-answer evaluator.
    It requires real native full trace; no output recovery or EOS synthesis.
    """
    if type(expected_bytes) is not bytes or type(physical_ticks) is not int or physical_ticks<=0 or type(max_tokens) is not int or max_tokens<=0:raise ValueError('invalid metric contract')
    ids=result.get('selected_decoder_decision_token_ids');surface=result.get('selected_surface_token_ids');trace=result.get('token_evidence_trace');finish=result.get('generation_finish_reason')
    if not isinstance(ids,list) or not isinstance(surface,list) or not isinstance(trace,list) or not trace or len(trace)>max_tokens or any(type(t) is not int for t in ids+surface):raise ValueError('missing native decision trace')
    chosen=[];eventless=0
    for row in trace:
        event=row.get('mesh_event_available');decision=row.get('decision',{})
        if type(event) is not bool:raise ValueError('missing actual event')
        eventless+=int(not event)
        if decision.get('committed'):
            token=decision.get('selected_token_id')
            if not event or type(token) is not int or token!=row.get('argmax_token_id'):raise ValueError('decision not backed by physical argmax')
            chosen.append(token)
    if chosen!=ids or eos in ids[:-1] or surface!=[t for t in ids if t!=eos]:raise ValueError('native surface/commit mismatch')
    terminated=bool(ids and ids[-1]==eos)
    if terminated!=(finish=='learned_eos'):raise ValueError('EOS event/finish mismatch')
    produced=raw(vocab,surface);exact=produced==expected_bytes
    return dict(raw_bytes_hex=produced.hex(),expected_bytes_hex=expected_bytes.hex(),literal_equal=exact,observed_eos=terminated,eventless=eventless,complete=exact and terminated and eventless==0,physical_ticks=physical_ticks,committed_tokens=len(ids))
