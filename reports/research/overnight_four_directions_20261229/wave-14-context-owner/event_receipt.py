"""Public source-event interval receipt; actual physical clocks, no fake adjacency."""
from collections import Counter
import hashlib,json
from conditional import kbytes
from literal_ledger import snapshot,row_fingerprint,source_from_key
from layout import raw
def hash_event(e):
    v=[e[k] for k in ('text','ids','start','end','frames','source_code','decoder_executed')]
    return hashlib.sha256(json.dumps(v,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def valid_event(e,vocab):
    try:
        if type(e['start']) is not int or type(e['end']) is not int or e['end']<e['start']+2:return False
        if not e['decoder_executed'] or raw(vocab,e['ids'])!=b' '+e['text'].encode():return False
        f=e['frames']
        if [x['tick'] for x in f]!=list(range(e['start'],e['end']+1)):return False
        if [x['role'] for x in f[:2]]!=['source','motor'] or any(x['role']!='decoder' for x in f[2:]):return False
        return e['seal']==hash_event(e)
    except (TypeError,KeyError,ValueError,UnicodeError,IndexError):return False
def event_key(rows,onset,vocab):
    if len(rows)<2:return None
    a,b=rows[-2:]
    if not valid_event(a,vocab) or not valid_event(b,vocab):return None
    if a['end']+1!=b['start'] or b['end']+1!=onset:return None
    return (a['text'],b['text'])
class EventLedger:
    def __init__(self,h,vocab,owners):
        self.vocab=vocab;rows,self.version=snapshot(h)
        if set(rows)!=set(owners):raise ValueError('incomplete owner namespace')
        verify=h.check_language_owner_addresses([(i,ep,eid) for eid,(i,ep) in rows.items()])
        self.receipts={};self.counts=Counter()
        for eid,(i,ep) in rows.items():
            w=owners[eid];src,_=source_from_key(vocab,ep[5]['key']);history=event_key(w['history'],w['onset'],vocab)
            if history is None or not verify[i] or src!=w['source'].encode() or row_fingerprint(ep)!=w['fingerprint']:raise ValueError('invalid owner')
            key=kbytes(w['source'],history)
            self.receipts[eid]=(hashlib.sha256(key).hexdigest(),key,w['fingerprint']);self.counts[hashlib.sha256(key).hexdigest()]+=1
    def admit(self,h,text,rows,onset,candidates):
        try:resident,version=snapshot(h)
        except (ValueError,TypeError,KeyError,IndexError):return None,'stale'
        if version!=self.version:return None,'stale'
        hist=event_key(rows,onset,self.vocab);key=kbytes(text,hist)
        if key is None:return None,'invalid_event_interval'
        digest=hashlib.sha256(key).hexdigest();n=self.counts.get(digest,0)
        if n!=1:return None,'unknown' if n==0 else 'ambiguous'
        eligible=[]
        for eid in dict.fromkeys(candidates):
            if eid not in resident or eid not in self.receipts:continue
            i,ep=resident[eid];r=self.receipts[eid]
            if r[:2]!=(digest,key):continue
            if row_fingerprint(ep)!=r[2] or not h.check_language_owner_addresses([(i,ep,eid)])[i]:return None,'stale_candidate'
            eligible.append(eid)
        return (eligible[0],'admitted') if len(eligible)==1 else (None,'not_returned')
