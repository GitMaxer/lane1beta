"""Lossless past-byte receipt + UTF8-safe display cue, detached reference."""
import codecs,hashlib
from ziwago.app.tokenizer import _GPT2_BYTE_DECODER

def digest(b):return hashlib.sha256(b).hexdigest()
def raw(raw_vocab,ids):
    out=bytearray()
    for i in ids:
        if type(i) is not int or i not in raw_vocab or i==50256:raise ValueError('invalid text token')
        out.extend(_GPT2_BYTE_DECODER[x] for x in raw_vocab[i])
    return bytes(out)
def safe_past(raw_vocab,observed_ids,limit):
    if type(limit) is not int or limit<1:raise ValueError('invalid limit')
    pre=raw(raw_vocab,observed_ids)
    suffix=raw(raw_vocab,observed_ids[-limit:])
    start=len(pre)-len(suffix)
    dec=codecs.getincrementaldecoder('utf-8')('strict')
    text=dec.decode(pre,final=False)
    pending=dec.getstate()[0]
    end=len(pre)-len(pending)
    left=min(start,end)
    while left>0 and left<end and pre[left]&0xc0==0x80:left-=1
    safe=pre[left:end].decode('utf-8','strict')
    assert text.encode('utf-8')==pre[:end]
    return safe,dict(prefix_sha=digest(pre),prefix_len=len(pre),previous_slice_start=start,previous_slice_end=len(pre),visible_start=left,visible_end=end,pending_hex=pending.hex(),safe_hex=pre[left:end].hex(),left_expanded=max(0,start-left),prior_slice_hex=suffix.hex())
def cue(prompt,raw_vocab,observed_ids,limit):
    if not observed_ids:return prompt,safe_past(raw_vocab,[],limit)[1]
    ctx,r=safe_past(raw_vocab,observed_ids,limit)
    return prompt+('\n'+ctx if ctx else ''),r
def occurrence(source_sha,row_cursor,row_bytes,offset):
    if type(row_cursor) is not int or row_cursor<1 or type(offset) is not int or offset<0:raise ValueError('invalid occurrence')
    if not isinstance(source_sha,str) or len(source_sha)!=64:raise ValueError('invalid source')
    return dict(corpus_sha=source_sha,row_cursor=row_cursor,row_sha=digest(row_bytes),window_offset=offset)
def certify(rows,expected_targets):
    """Check actual local physical window and terminal writer attempt.
    Accepted episode additionally needs exact stored hashes, native owner check.
    A rejected duplicate remains an observation, never an invented owner.
    """
    try:
        if len(rows['credits'])!=len(expected_targets) or not expected_targets:return False
        q=rows['query']; credits=rows['credits'];address=rows['event']
        if not q or q['after']<=q['before'] or q['before']!=rows['before']:return False
        previous=q['after'];pair_id=credits[0]['receipt']['pair_id']
        for i,(credit,target) in enumerate(zip(credits,expected_targets)):
            r=credit['receipt']
            if (r['target_position']!=i or r['target_token_id']!=target or r['prefix_ids']!=expected_targets[:i]
                or r['pair_id']!=pair_id or r['event_id']!=address['event_id']
                or r['window_offset']!=address['window_offset'] or r['event_position']!=address['window_offset']+i
                or credit['before']!=previous or credit['after']<=credit['before']):return False
            if credit['frames']!=list(range(credit['before']+1,credit['after']+1)):return False
            previous=credit['after']
        if rows['report_receipts']!=[c['receipt'] for c in credits] or rows['after']!=previous:return False
        writes=rows['stores']
        if len(writes)!=1:return False
        s=writes[0]
        if s['tick']!=previous or s['onset_hashes']!=q['hashes'] or s['receipt']!=credits[-1]['receipt']:return False
        if s['accepted']:
            return (s['stored_hashes']==q['hashes'] and s['stored_receipt']==s['receipt']
                    and s['native_address_verified'] is True and type(s['eid']) is int)
        return 'eid' not in s and s['before']==s['after']
    except (KeyError,TypeError,IndexError,ValueError):
        return False
