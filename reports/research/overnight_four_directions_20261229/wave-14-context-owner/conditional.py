"""Conditional literal ownership: ordered observed context, independent ranking and receipt gate."""
from collections import Counter
import hashlib,heapq,json,math
from literal_ledger import snapshot,row_fingerprint,source_from_key
from packed import WIDTH
def digest(b):return hashlib.sha256(b).hexdigest()
def history_key(rows,onset):
    """Only exactly contiguous two tagged physical observations ending before onset."""
    if len(rows)<2:return None
    a,b=rows[-2:]
    if a['tick']+1!=b['tick'] or b['tick']+1!=onset:return None
    if not all(r.get('verified') and isinstance(r.get('text'),str) and r['text'] and r.get('input_sha') for r in (a,b)):return None
    return (a['text'],b['text'])
def kbytes(text,history):
    if history is None:return None
    return json.dumps([text,*history],ensure_ascii=False,separators=(',',':')).encode('utf-8')
def score_parts(row,source,history):
    sd=(row['source_code']^source).bit_count()/WIDTH
    hd=1. if history is None else sum((a^b).bit_count() for a,b in zip(row['history_codes'],history))/(2*WIDTH)
    return 1-sd,1-hd
def rank(codes,source,history,weight,k=5,candidates=None):
    if not math.isfinite(weight) or not 0<=weight<=1.1:raise ValueError('weight')
    it=codes if candidates is None else dict.fromkeys(candidates)
    results=[]
    for eid in it:
        if eid not in codes:continue
        s,h=score_parts(codes[eid],source,history)
        results.append((s+weight*h,eid,s,h))
    return sorted(results,key=lambda x:(-x[0],x[1]))[:k]
def chemistry_weight(ach):
    if not math.isfinite(ach) or not 0<=ach<=1:raise ValueError('ACh')
    return .15+.9*(1-ach)
class Ledger:
    def __init__(self,h,vocab,owners):
        rows,self.version=snapshot(h)
        if set(rows)!=set(owners):raise ValueError('incomplete owner namespace')
        verify=h.check_language_owner_addresses([(i,ep,eid) for eid,(i,ep) in rows.items()])
        self.receipts={};self.counts=Counter()
        for eid,(i,ep) in rows.items():
            w=owners[eid];src,_=source_from_key(vocab,ep[5]['key'])
            history=history_key(w['history'],w['onset'])
            if history is None or not verify[i] or src!=w['source'].encode() or row_fingerprint(ep)!=w['fingerprint']:raise ValueError('invalid owner')
            key=kbytes(w['source'],history)
            self.receipts[eid]=(digest(key),key,w['fingerprint'])
            self.counts[digest(key)]+=1
    def admit(self,h,text,rows,onset,candidates):
        try:resident,version=snapshot(h)
        except (ValueError,TypeError,KeyError,IndexError):return None,'stale'
        if version!=self.version:return None,'stale'
        hist=history_key(rows,onset);key=kbytes(text,hist)
        if key is None:return None,'missing_or_gap'
        n=self.counts.get(digest(key),0)
        if n!=1:return None,'unknown' if n==0 else 'ambiguous'
        eligible=[]
        for eid in dict.fromkeys(candidates):
            if eid not in resident or eid not in self.receipts:continue
            i,ep=resident[eid];r=self.receipts[eid]
            if r[:2]!=(digest(key),key):continue
            if row_fingerprint(ep)!=r[2] or not h.check_language_owner_addresses([(i,ep,eid)])[i]:return None,'stale_candidate'
            eligible.append(eid)
        return (eligible[0],'admitted') if len(eligible)==1 else (None,'not_returned')
