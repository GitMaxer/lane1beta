"""Full native owner namespace with explicit unconditional controls, conditional query scope."""
import hashlib
from collections import Counter
from conditional import history_key,kbytes
from literal_ledger import snapshot,row_fingerprint,source_from_key
from packed import WIDTH
from event_receipt import event_key
class ScopedLedger:
    def __init__(self,h,vocab,owners,event_mode=False):
        self.vocab=vocab;self.event_mode=event_mode;resident,self.version=snapshot(h);assert set(resident)==set(owners)
        verify=h.check_language_owner_addresses([(i,ep,eid) for eid,(i,ep) in resident.items()])
        self.owners=owners;self.counts=Counter();self.receipts={};self.control_receipts={};self.control_counts=Counter();controls=set();conditional=set()
        for eid,(i,ep) in resident.items():
            w=owners[eid];src,_=source_from_key(vocab,ep[5]['key'])
            assert verify[i] and src==w['source'].encode() and row_fingerprint(ep)==w['fingerprint']
            if w['history'] is None:
                controls.add(w['source']);self.control_counts[w['source']]+=1;self.control_receipts[eid]=(w['source'],w['fingerprint']);continue
            hist=self.key(w['history'],w['onset']);assert hist is not None
            conditional.add(w['source']);key=kbytes(w['source'],hist)
            self.receipts[eid]=(hashlib.sha256(key).hexdigest(),key,w['fingerprint']);self.counts[hashlib.sha256(key).hexdigest()]+=1
        if controls&conditional:raise ValueError('mixed unconditional and conditional source')
    def key(self,history,onset):return event_key(history,onset,self.vocab) if self.event_mode else history_key(history,onset)
    def rank(self,source,history,k=5):
        ranks=[]
        for eid,w in self.owners.items():
            s=1-(source^w['source_code']).bit_count()/WIDTH
            ctx=0. if history is None or w['history_codes'] is None else 1-sum((a^b).bit_count() for a,b in zip(w['history_codes'],history))/(2*WIDTH)
            ranks.append((s+.6*ctx,eid,s,ctx))
        return sorted(ranks,key=lambda x:(-x[0],x[1]))[:k]
    def admit(self,h,text,rows,onset,candidates,unconditional=False):
        try:resident,version=snapshot(h)
        except (ValueError,TypeError,KeyError,IndexError):return None,'stale'
        if version!=self.version:return None,'stale'
        if unconditional:
            if self.control_counts.get(text,0)!=1:return None,'unconditional_missing_or_ambiguous'
            eligible=[]
            for eid in dict.fromkeys(candidates):
                if eid not in resident or eid not in self.control_receipts:continue
                i,ep=resident[eid];r=self.control_receipts[eid]
                if r[0]!=text:continue
                if row_fingerprint(ep)!=r[1] or not h.check_language_owner_addresses([(i,ep,eid)])[i]:return None,'stale_candidate'
                eligible.append(eid)
            return (eligible[0],'unconditional_admitted') if len(eligible)==1 else (None,'not_returned')
        hist=self.key(rows,onset);key=kbytes(text,hist)
        if key is None:return None,'missing_or_gap'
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
