"""Immutable observation receipts for experimental trusted producer, not an auth boundary."""
from collections import Counter
import hashlib,json
from conditional import Ledger,history_key,kbytes
from literal_ledger import snapshot,row_fingerprint,source_from_key
from layout import raw
def transcript_digest(row):
    # All fields required, no mutable owner/response IDs in source observation.
    body=[row[k] for k in ('text','ids','tick','input_sha','source_code','ec','dg','ca3','context')]
    return hashlib.sha256(json.dumps(body,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def seal(row):
    r=dict(row);r['ids']=tuple(r['ids']);r['seal']=transcript_digest(r);return r
def validated(rows,onset,vocab):
    h=history_key(rows,onset)
    if h is None:return None
    try:
        for r in rows[-2:]:
            if type(r['tick']) is not int or any(type(i) is not int or i<0 for i in r['ids']):return None
            if raw(vocab,r['ids'])!=b' '+r['text'].encode('utf-8','strict'):return None
            if r.get('seal')!=transcript_digest(r):return None
    except (TypeError,KeyError,ValueError,UnicodeError,IndexError):return None
    return h
class StrictLedger(Ledger):
    def __init__(self,h,vocab,owners):
        if any(validated(w['history'],w['onset'],vocab) is None for w in owners.values()):raise ValueError('bad observation receipt')
        super().__init__(h,vocab,owners);self.vocab=vocab
    def admit(self,h,text,rows,onset,candidates):
        if validated(rows,onset,self.vocab) is None:return None,'invalid_observation'
        return super().admit(h,text,rows,onset,candidates)
